//! 3x3 median, two output rows at a time.
//!
//! The windows of the rows `y` and `y + 1` share those two rows. Each shared column is one exchange; of the six
//! shared values of a window only the ranks 1 to 4 can be its median, and one network finds them for both rows.
//! A second network then selects the median from these four values and the three of the row that only one window
//! has: `y - 1` for the upper row and `y + 2` for the lower one.
//!
//! The rows are read where they are. Only the groups at the two ends of a row, whose windows reach past it, are read
//! from short copies of those ends with the edge pixel repeated.

use super::median::{LANES, Lane, Rows, exchange, listed, repeat_edges};
use crate::bands::{Lines, OutBuf};

/// The values of ranks 1 to 4 of the six in three ascending columns of two, `values[2 * column + rank]`.
#[inline(always)]
pub(super) fn shared_middle(values: &mut [Lane; 6]) -> [Lane; 4] {
    median9_shared!(values, exchange)
}

/// The median of a 3x3 window from the ascending shared middle, `values[..4]`, and the three values of its own
/// row, `values[4..]`.
#[inline(always)]
pub(super) fn select_median(values: &mut [Lane; 7]) -> Lane {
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

/// Bytes of the copy of one end of a row: two lane groups and up to two pixels on both sides.
const END: usize = 2 * LANES + 16;

/// The byte of the row that the copy of its tail starts at: two lane groups before the end, or the first one for a
/// row that is copied whole.
fn tail_from<const CN: usize>(len: usize) -> usize {
    if len < 2 * LANES + CN {
        0
    } else {
        len - 2 * LANES
    }
}

/// The copies of the two ends of a row: `head[CN + x]` is the byte `x` of the row, and `tail[CN + x]` the byte
/// `tail_from + x`. Each holds the pixel before and after the bytes its
/// lane groups cover, with the edge pixel repeated outside the row.
#[inline(always)]
fn copy_ends<const CN: usize>(row: &[u8], head: &mut [u8; END], tail: &mut [u8; END]) {
    const NEAR: usize = 2 * LANES;
    let len = row.len();
    if len < NEAR + CN {
        // A short row is copied whole, and both ends are the same.
        head[CN..][..len].copy_from_slice(row);
        repeat_edges(&mut head[..], CN, len, CN);
        *tail = *head;
        return;
    }
    head[CN..][..LANES + CN].copy_from_slice(&row[..LANES + CN]);
    tail[..NEAR + CN].copy_from_slice(&row[len - NEAR - CN..]);
    for i in 0..CN {
        head[i] = row[i];
        tail[NEAR + CN + i] = row[len - CN + i];
    }
}

/// Filters pairs of rows into `band`, the first being the rows `2 * first` and `2 * first + 1`. The last pair of
/// a picture of odd height has only its upper row.
pub(super) fn band3<'a, const CN: usize>(
    rows: Rows<'_>,
    first: usize,
    band: OutBuf<'a>,
) -> &'a mut [u8] {
    let len = rows.row_len;
    let from = tail_from::<CN>(len);
    // The head and the tail of the rows `y - 1 ..= y + 2`.
    let mut ends = [[[0; END]; 4]; 2];
    band.write_rows(2 * len, |k, pair| {
        let y = 2 * (first + k);
        let source: [&[u8]; 4] = std::array::from_fn(|line| rows.window(y, line, 1));
        let [head, tail] = &mut ends;
        for ((head, tail), row) in head.iter_mut().zip(tail.iter_mut()).zip(source) {
            copy_ends::<CN>(row, head, tail);
        }
        let [head, tail] = ends
            .each_ref()
            .map(|end| Lines::new(end.each_ref().map(|line| line.as_slice())));
        let inside = Lines::new(source);
        let filter = |lines: Lines<'_, 4>, at: usize| {
            let group = lines.group::<LANES>(at, 2 * CN);
            medians(|line, column| Lane::from(group.load(line, column * CN))).map(Lane::to_array)
        };
        pair.write_groups_inside::<LANES>(
            len,
            CN,
            |start| filter(inside, start - CN),
            |start| {
                if start == 0 {
                    filter(head, 0)
                } else {
                    filter(tail, start - from)
                }
            },
        )
    })
}
