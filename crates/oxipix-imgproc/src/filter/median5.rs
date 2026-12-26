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

/// Copies `row` into `line`, widened by two pixels on both sides.
#[inline(always)]
fn widen<const CN: usize>(row: &[u8], line: &mut [u8]) {
    line[2 * CN..][..row.len()].copy_from_slice(row);
    repeat_edges(line, 2 * CN, row.len(), CN);
}

/// The medians of the lane group at the start of `lines` in the upper and in the lower row. The lines are the
/// four ranks of the sorted shared columns, then the row above them and the row below.
#[inline(always)]
fn medians<const CN: usize>(lines: [&[u8]; 6]) -> [Lane; 2] {
    let at = |i: usize| load(lines[i % 4], i / 4 * CN);
    let shared = shared_middle(&mut listed!(at;
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19));
    let of_row = |line: &[u8]| {
        let at = |i: usize| {
            if i < 6 {
                shared[i]
            } else {
                load(line, (i - 6) * CN)
            }
        };
        select_median(&mut listed!(at; 0 1 2 3 4 5 6 7 8 9 10))
    };
    [of_row(lines[4]), of_row(lines[5])]
}

/// Filters pairs of rows into `band`, the first being the rows `2 * first` and `2 * first + 1`. The last pair of
/// a picture of odd height has only its upper row.
pub(super) fn band5<'a, const CN: usize>(
    rows: Rows<'_>,
    first: usize,
    band: OutBuf<'a>,
) -> &'a mut [u8] {
    let len = rows.row_len;
    // A constant, like the offsets of the loads, so that they need no bounds checks.
    let span = LANES + 4 * CN;
    let mut lines: [Vec<u8>; 6] = std::array::from_fn(|_| vec![0; len + 4 * CN]);
    let mut out = vec![0u8; 2 * len];
    band.write_rows(2 * len, |k, pair| {
        let y = 2 * (first + k);
        sort_shared::<CN>(rows, y, &mut lines[..4]);
        widen::<CN>(rows.window(y, 0, 2), &mut lines[4]);
        widen::<CN>(rows.window(y, 5, 2), &mut lines[5]);
        let (upper, lower) = out.split_at_mut(len);
        for start in groups(len) {
            let parts: [&[u8]; 6] = std::array::from_fn(|i| &lines[i][start..][..span]);
            let [above, below] = medians::<CN>(parts);
            upper[start..][..LANES].copy_from_slice(&above.to_array());
            lower[start..][..LANES].copy_from_slice(&below.to_array());
        }
        let done = &out[..pair.len()];
        pair.zip_from(done, done, |value, _| value)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lanes of `count` bytes of zeros and ones whose first `count - ones` are zero.
    fn ascending<const N: usize>(ones: usize, at: usize) -> u8 {
        u8::from(at >= N - ones)
    }

    /// The 0-1 principle on every input whose columns of four are sorted: five columns, 0 to 4 ones each.
    #[test]
    fn the_shared_network_gives_the_middle_ranks() {
        for case in 0..5_usize.pow(5) {
            let ones: [usize; 5] = std::array::from_fn(|c| case / 5_usize.pow(c as u32) % 5);
            let mut wires: [Lane; 20] =
                std::array::from_fn(|i| Lane::from([ascending::<4>(ones[i / 4], i % 4); LANES]));
            let total: usize = ones.iter().sum();
            let want: [Lane; 6] =
                std::array::from_fn(|r| Lane::from([ascending::<20>(total, 7 + r); LANES]));
            assert_eq!(shared_middle(&mut wires), want, "ones per column {ones:?}");
        }
    }

    /// Every sorted shared middle with every row: the median of 25 is the sixth smallest of these eleven.
    #[test]
    fn the_selection_gives_the_median_of_the_window() {
        for shared in 0..=6_usize {
            for row in 0..32_usize {
                let mut wires: [Lane; 11] = std::array::from_fn(|i| {
                    let bit = if i < 6 {
                        ascending::<6>(shared, i)
                    } else {
                        (row >> (i - 6) & 1) as u8
                    };
                    Lane::from([bit; LANES])
                });
                let want = u8::from(shared + row.count_ones() as usize >= 6);
                assert_eq!(
                    select_median(&mut wires),
                    Lane::from([want; LANES]),
                    "shared {shared} row {row}"
                );
            }
        }
    }
}
