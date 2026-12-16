//! 3x3 median, two output rows at a time.
//!
//! The windows of the rows `y` and `y + 1` share those two rows. Each shared column is one exchange; of the six
//! shared values of a window only the ranks 1 to 4 can be its median, and one network finds them for both rows.
//! A second network then selects the median from these four values and the three of the row that only one window
//! has: `y - 1` for the upper row and `y + 2` for the lower one. The rows are copied into lines widened by their
//! edge pixels; two of the four lines of a pair are still there from the pair before.

use super::median::{LANES, Lane, Rows, exchange, listed, repeat_edges};
use crate::bands::OutBuf;

/// The values of ranks 1 to 4 of the six in three ascending columns of two, `values[2 * column + rank]`.
#[inline(always)]
fn shared_middle(values: &mut [Lane; 6]) -> [Lane; 4] {
    median9_shared!(values, exchange)
}

/// The median of a 3x3 window from the ascending shared middle, `values[..4]`, and the three values of its own
/// row, `values[4..]`.
#[inline(always)]
fn select_median(values: &mut [Lane; 7]) -> Lane {
    median9_of_shared!(values, exchange)
}

/// The medians of one lane group, in the upper and in the lower row. `at(line, column)` loads the group of `line`
/// that lies `column` pixels to the right of the leftmost one of the windows. The lines are the rows
/// `y - 1 ..= y + 2`.
#[inline(always)]
fn medians(at: impl Fn(usize, usize) -> Lane + Copy) -> [Lane; 2] {
    let cell = |i: usize| at(1 + i % 2, i / 2);
    let mut columns = listed!(cell; 0 1 2 3 4 5);
    exchange(&mut columns, 0, 1);
    exchange(&mut columns, 2, 3);
    exchange(&mut columns, 4, 5);
    let shared = shared_middle(&mut columns);
    let of_row = |line: usize| {
        let value = |i: usize| if i < 4 { shared[i] } else { at(line, i - 4) };
        select_median(&mut listed!(value; 0 1 2 3 4 5 6))
    };
    [of_row(0), of_row(3)]
}

/// Copies row `y + k - 1` into the middle of `line` and repeats its edge pixels in the pixel on both sides.
#[inline(always)]
fn widen<const CN: usize>(rows: Rows<'_>, y: usize, k: usize, line: &mut [u8]) {
    let row = rows.window(y, k, 1);
    line[CN..][..row.len()].copy_from_slice(row);
    repeat_edges(line, CN, row.len(), CN);
}

/// Filters pairs of rows into `band`, the first being the rows `2 * first` and `2 * first + 1`. The last pair of
/// a picture of odd height has only its upper row.
pub(super) fn band3<'a, const CN: usize>(
    rows: Rows<'_>,
    first: usize,
    band: OutBuf<'a>,
) -> &'a mut [u8] {
    let len = rows.row_len;
    // The rows `y - 1 ..= y + 2`.
    let mut lines: [Vec<u8>; 4] = std::array::from_fn(|_| vec![0; len + 2 * CN]);
    band.write_rows(2 * len, |k, pair| {
        let y = 2 * (first + k);
        // The rows `y - 1` and `y` were the last two of the pair before.
        let kept = if k == 0 { 0 } else { 2 };
        if k > 0 {
            lines.rotate_left(2);
        }
        for (i, line) in lines.iter_mut().enumerate().skip(kept) {
            widen::<CN>(rows, y, i, line);
        }
        assert!(lines.iter().all(|line| line.len() == len + 2 * CN));
        let parts: [*const u8; 4] = std::array::from_fn(|line| lines[line].as_ptr());
        pair.write_groups::<LANES>(len, |start| {
            medians(|line, column| {
                // SAFETY: a group starts at most `len - LANES` bytes into the row and there are three columns,
                // so the load ends inside the line of `len + 2 * CN` bytes.
                Lane::from(unsafe {
                    parts[line]
                        .add(start + column * CN)
                        .cast::<[u8; LANES]>()
                        .read_unaligned()
                })
            })
            .map(Lane::to_array)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::median::tests::{gives_the_middle_ranks, selects_the_median};

    #[test]
    fn the_networks_select_the_median() {
        gives_the_middle_ranks::<2, 6, 4>(shared_middle, 1);
        selects_the_median::<4, 7>(select_median);
    }
}
