//! 5x5 median, two output rows at a time.
//!
//! The windows of the rows `y` and `y + 1` share the rows `y - 1 ..= y + 2`. Every column of those four rows is
//! sorted once. Of the 20 shared values of a window only the ranks 7 to 12 can be its median, because the fifth
//! row moves the middle of the window by at most five places, and one network finds them for both rows. A second
//! network then selects the median from these six values and the five of the row that only one window has:
//! `y - 2` for the upper row and `y + 3` for the lower one.

use super::median::lanes::Lanes;
#[cfg(target_arch = "x86_64")]
use super::median::lanes::use_avx2;
use super::median::{LANES, Lane, Rows, exchange, groups, listed, load, repeat_edges};
use crate::bands::OutBuf;

/// Sorts a column of the four shared rows, smallest first.
#[inline(always)]
fn sort4<L: Lanes>(values: &mut [L; 4]) {
    column4!(values, exchange);
}

/// The values of ranks 7 to 12 of the 20 in five ascending columns of four, `values[4 * column + rank]`.
#[inline(always)]
pub(super) fn shared_middle<L: Lanes>(values: &mut [L; 20]) -> [L; 6] {
    median25_shared!(values, exchange)
}

/// The median of a 5x5 window from the ascending shared middle, `values[..6]`, and the five values of its own
/// row, `values[6..]`.
#[inline(always)]
pub(super) fn select_median<L: Lanes>(values: &mut [L; 11]) -> L {
    median25_of_shared!(values, exchange)
}

/// Sorts every column of the four rows shared by the output rows `y` and `y + 1` into `lines`, one line per
/// rank, widened by two pixels on both sides.
#[inline(always)]
fn sort_shared<L: Lanes, const CN: usize>(rows: Rows<'_>, y: usize, lines: &mut [Vec<u8>]) {
    let source: [&[u8]; 4] = std::array::from_fn(|k| rows.window(y, k, 1));
    for start in groups(rows.row_len) {
        let at = |k: usize| load::<L>(source[k], start);
        let mut values = listed!(at; 0 1 2 3);
        sort4(&mut values);
        for (line, value) in lines.iter_mut().zip(values) {
            line[2 * CN + start..][..LANES].copy_from_slice(&value.to_bytes());
        }
    }
    for line in lines {
        repeat_edges(line, 2 * CN, rows.row_len, CN);
    }
}

/// Copies `row` into the middle of `line` and repeats its edge pixels in the `pad` bytes on both sides.
#[inline(always)]
fn widen(row: &[u8], line: &mut [u8], pad: usize, channels: usize) {
    line[pad..][..row.len()].copy_from_slice(row);
    repeat_edges(line, pad, row.len(), channels);
}

/// The medians of one lane group, in the upper and in the lower row. `at(line, column)` loads the group of `line`
/// that lies `column` pixels to the right of the leftmost one of the windows. The lines are the four ranks of the
/// sorted shared columns, then the row above them and the row below.
#[inline(always)]
fn medians<L: Lanes>(at: impl Fn(usize, usize) -> L + Copy) -> [L; 2] {
    let rank = |i: usize| at(i % 4, i / 4);
    let shared = shared_middle(&mut listed!(rank;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19));
    [of_row(&shared, at, 4), of_row(&shared, at, 5)]
}

/// The median of the window that has `line` for its own row. A function and not a closure, for the AVX2 entry.
#[inline(always)]
fn of_row<L: Lanes>(shared: &[L; 6], at: impl Fn(usize, usize) -> L, line: usize) -> L {
    let value = |i: usize| if i < 6 { shared[i] } else { at(line, i - 6) };
    select_median(&mut listed!(value; 0 1 2 3 4 5 6 7 8 9 10))
}

/// Writes the two output rows that begin at row `y`, with the lanes `$lanes`. `$lines` are the six scratch lines.
///
/// A macro and not a generic function: the closure that places the groups has to be written in the function that
/// enables AVX2, or it is compiled without it and every lane operation is a call.
macro_rules! write_pair {
    ($lanes:ty, $rows:ident, $y:ident, $lines:ident, $pair:ident) => {{
        let len = $rows.row_len;
        let whole = len / LANES;
        sort_shared::<$lanes, CN>($rows, $y, &mut $lines[..4]);
        widen($rows.window($y, 0, 2), &mut $lines[4], 2 * CN, CN);
        widen($rows.window($y, 5, 2), &mut $lines[5], 2 * CN, CN);
        // The groups that start at a multiple of the lane width, as slices of one length for every line and
        // column, so that one bounds check covers all the loads of a group.
        let chunks: [[&[[u8; LANES]]; 5]; 6] = std::array::from_fn(|line| {
            std::array::from_fn(|column| &$lines[line][column * CN..].as_chunks().0[..whole])
        });
        $pair.write_groups::<LANES>(len, |start| {
            let both = if start.is_multiple_of(LANES) {
                let group = start / LANES;
                medians(|line, column| <$lanes>::from_bytes(chunks[line][column][group]))
            } else {
                medians(|line, column| load::<$lanes>(&$lines[line], start + column * CN))
            };
            both.map(<$lanes>::to_bytes)
        })
    }};
}

/// [`write_pair!`] with AVX2 lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn write_pair_avx2<'a, const CN: usize>(
    rows: Rows<'_>,
    y: usize,
    lines: &mut [Vec<u8>; 6],
    pair: OutBuf<'a>,
) -> &'a mut [u8] {
    use super::median::lanes::Avx2;
    write_pair!(Avx2, rows, y, lines, pair)
}

/// Filters pairs of rows into `band`, the first being the rows `2 * first` and `2 * first + 1`. The last pair of
/// a picture of odd height has only its upper row. The AVX2 lanes are taken where `WIDE` allows them and the CPU
/// has them.
pub(super) fn band5<'a, const CN: usize, const WIDE: bool>(
    rows: Rows<'_>,
    first: usize,
    band: OutBuf<'a>,
) -> &'a mut [u8] {
    let len = rows.row_len;
    let mut lines: [Vec<u8>; 6] = std::array::from_fn(|_| vec![0; len + 4 * CN]);
    band.write_rows(2 * len, |k, pair| {
        let y = 2 * (first + k);
        #[cfg(target_arch = "x86_64")]
        if use_avx2(WIDE) {
            // SAFETY: `use_avx2` is true only when the CPU has AVX2.
            return unsafe { write_pair_avx2::<CN>(rows, y, &mut lines, pair) };
        }
        write_pair!(Lane, rows, y, lines, pair)
    })
}
