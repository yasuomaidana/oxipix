//! 5x5 median, two output rows at a time.
//!
//! The windows of the rows `y` and `y + 1` share the rows `y - 1 ..= y + 2`. Every column of those four rows is
//! sorted once. Of the 20 shared values of a window only the ranks 7 to 12 can be its median, because the fifth
//! row moves the middle of the window by at most five places, and one network finds them for both rows. A second
//! network then selects the median from these six values and the five of the row that only one window has:
//! `y - 2` for the upper row and `y + 3` for the lower one.

use super::median::{LANES, Lane, Rows, exchange, groups, listed, load, repeat_edges};
use crate::bands::OutBuf;

/// Sorts a column of the four shared rows, smallest first.
#[inline(always)]
fn sort4(values: &mut [Lane; 4]) {
    column4!(values, exchange);
}

/// The values of ranks 7 to 12 of the 20 in five ascending columns of four, `values[4 * column + rank]`.
#[inline(always)]
fn shared_middle(values: &mut [Lane; 20]) -> [Lane; 6] {
    median25_shared!(values, exchange)
}

/// The median of a 5x5 window from the ascending shared middle, `values[..6]`, and the five values of its own
/// row, `values[6..]`.
#[inline(always)]
fn select_median(values: &mut [Lane; 11]) -> Lane {
    median25_of_shared!(values, exchange)
}

/// Sorts every column of the four rows shared by the output rows `y` and `y + 1` into `lines`, one line per
/// rank, widened by two pixels on both sides.
#[inline(always)]
fn sort_shared<const CN: usize>(rows: Rows<'_>, y: usize, lines: &mut [Vec<u8>]) {
    let source: [&[u8]; 4] = std::array::from_fn(|k| rows.window(y, k, 1));
    for start in groups(rows.row_len) {
        let at = |k: usize| load(source[k], start);
        let mut values = listed!(at; 0 1 2 3);
        sort4(&mut values);
        for (line, value) in lines.iter_mut().zip(values) {
            line[2 * CN + start..][..LANES].copy_from_slice(&value.to_array());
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
fn medians(at: impl Fn(usize, usize) -> Lane + Copy) -> [Lane; 2] {
    let rank = |i: usize| at(i % 4, i / 4);
    let shared = shared_middle(&mut listed!(rank;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19));
    let of_row = |line: usize| {
        let value = |i: usize| if i < 6 { shared[i] } else { at(line, i - 6) };
        select_median(&mut listed!(value; 0 1 2 3 4 5 6 7 8 9 10))
    };
    [of_row(4), of_row(5)]
}

/// Filters pairs of rows into `band`, the first being the rows `2 * first` and `2 * first + 1`. The last pair of
/// a picture of odd height has only its upper row.
pub(super) fn band5<'a, const CN: usize>(
    rows: Rows<'_>,
    first: usize,
    band: OutBuf<'a>,
) -> &'a mut [u8] {
    let len = rows.row_len;
    let whole = len / LANES;
    let mut lines: [Vec<u8>; 6] = std::array::from_fn(|_| vec![0; len + 4 * CN]);
    band.write_rows(2 * len, |k, pair| {
        let y = 2 * (first + k);
        sort_shared::<CN>(rows, y, &mut lines[..4]);
        widen(rows.window(y, 0, 2), &mut lines[4], 2 * CN, CN);
        widen(rows.window(y, 5, 2), &mut lines[5], 2 * CN, CN);
        // The groups that start at a multiple of the lane width, as slices of one length for every line and
        // column, so that one bounds check covers all the loads of a group.
        let chunks: [[&[[u8; LANES]]; 5]; 6] = std::array::from_fn(|line| {
            std::array::from_fn(|column| &lines[line][column * CN..].as_chunks().0[..whole])
        });
        pair.write_groups::<LANES>(len, |start| {
            let both = if start.is_multiple_of(LANES) {
                let group = start / LANES;
                medians(|line, column| Lane::from(chunks[line][column][group]))
            } else {
                medians(|line, column| load(&lines[line], start + column * CN))
            };
            both.map(Lane::to_array)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::median::tests::{gives_the_middle_ranks, selects_the_median};

    #[test]
    fn the_networks_select_the_median() {
        gives_the_middle_ranks::<4, 20, 6>(shared_middle, 7);
        selects_the_median::<6, 11>(select_median);
    }
}
