//! 3x3 median, two output rows at a time.
//!
//! The windows of the rows `y` and `y + 1` share those two rows. Each shared column is one exchange; of the six
//! shared values of a window only the ranks 1 to 4 can be its median, and one network finds them for both rows.
//! A second network then selects the median from these four values and the three of the row that only one window
//! has: `y - 1` for the upper row and `y + 2` for the lower one.
//!
//! The rows are read where they are. Only the groups at the two ends of a row, whose windows reach past it, are read
//! from short copies of those ends with the edge pixel repeated.

use super::median::lanes::Lanes;
use super::median::{LANES, Lane, Rows, exchange, listed, repeat_edges};
use crate::bands::{Lines, OutBuf};

/// The values of ranks 1 to 4 of the six in three ascending columns of two, `values[2 * column + rank]`.
#[inline(always)]
pub(super) fn shared_middle<L: Lanes>(values: &mut [L; 6]) -> [L; 4] {
    median9_shared!(values, exchange)
}

/// The median of a 3x3 window from the ascending shared middle, `values[..4]`, and the three values of its own
/// row, `values[4..]`.
#[inline(always)]
pub(super) fn select_median<L: Lanes>(values: &mut [L; 7]) -> L {
    median9_of_shared!(values, exchange)
}

/// The medians of one lane group, in the upper and in the lower row. `at(line, column)` loads the group of `line`
/// that lies `column` pixels to the right of the leftmost one of the windows. The lines are the rows
/// `y - 1 ..= y + 2`.
#[inline(always)]
fn medians<L: Lanes>(at: impl Fn(usize, usize) -> L + Copy) -> [L; 2] {
    let cell = |i: usize| at(1 + i % 2, i / 2);
    let mut columns = listed!(cell; 0 1 2 3 4 5);
    exchange(&mut columns, 0, 1);
    exchange(&mut columns, 2, 3);
    exchange(&mut columns, 4, 5);
    let shared = shared_middle(&mut columns);
    [of_row(&shared, at, 0), of_row(&shared, at, 3)]
}

/// The median of the window that has `line` for its own row, from the shared middle of the pair. A function and
/// not a closure: a closure is not inlined into the AVX2 entry, and then neither are its lane operations.
#[inline(always)]
fn of_row<L: Lanes>(shared: &[L; 4], at: impl Fn(usize, usize) -> L, line: usize) -> L {
    let value = |i: usize| if i < 4 { shared[i] } else { at(line, i - 4) };
    select_median(&mut listed!(value; 0 1 2 3 4 5 6))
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

/// The medians of the lane groups that start at byte `at` of `lines`, in the upper and in the lower row.
#[inline(always)]
fn filter<L: Lanes, const CN: usize>(lines: Lines<'_, 4>, at: usize) -> [[u8; LANES]; 2] {
    let group = lines.group::<LANES>(at, 2 * CN);
    medians(|line, column| L::from_bytes(group.load(line, column * CN))).map(L::to_bytes)
}

/// The rows `y - 1 ..= y + 2` of one pair of output rows: as they are, and the copies of their two ends.
#[derive(Clone, Copy)]
struct Pair<'a> {
    inside: Lines<'a, 4>,
    head: Lines<'a, 4>,
    tail: Lines<'a, 4>,
    /// The byte of the row that `tail` starts at.
    from: usize,
}

impl Pair<'_> {
    /// Writes the two rows with the lanes of `wide`.
    #[inline(always)]
    fn write<'a, const CN: usize>(self, out: OutBuf<'a>, len: usize) -> &'a mut [u8] {
        out.write_groups_inside::<LANES>(
            len,
            CN,
            |start| filter::<Lane, CN>(self.inside, start - CN),
            |start| {
                if start == 0 {
                    filter::<Lane, CN>(self.head, 0)
                } else {
                    filter::<Lane, CN>(self.tail, start - self.from)
                }
            },
        )
    }

    /// Writes the two rows with AVX2 lanes. Everything it calls is inlined here, so that it is compiled for AVX2.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn write_avx2<'a, const CN: usize>(self, out: OutBuf<'a>, len: usize) -> &'a mut [u8] {
        use super::median::lanes::Avx2;
        out.write_groups::<LANES>(len, |start| {
            if start == 0 {
                filter::<Avx2, CN>(self.head, 0)
            } else if start >= LANES && start + LANES + CN <= len {
                filter::<Avx2, CN>(self.inside, start - CN)
            } else {
                filter::<Avx2, CN>(self.tail, start - self.from)
            }
        })
    }
}

/// Filters pairs of rows into `band`, the first being the rows `2 * first` and `2 * first + 1`. The last pair of
/// a picture of odd height has only its upper row.
pub(super) fn band3<'a, const CN: usize>(
    rows: Rows<'_>,
    first: usize,
    band: OutBuf<'a>,
) -> &'a mut [u8] {
    band3_with::<CN>(true, rows, first, band)
}

/// [`band3`], with the AVX2 lanes only where `avx2` allows them and the CPU has them.
pub(super) fn band3_with<'a, const CN: usize>(
    avx2: bool,
    rows: Rows<'_>,
    first: usize,
    band: OutBuf<'a>,
) -> &'a mut [u8] {
    #[cfg(target_arch = "x86_64")]
    let avx2 = avx2 && std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let _ = avx2;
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
        let lines = Pair {
            inside: Lines::new(source),
            head,
            tail,
            from,
        };
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: `avx2` is true only when the CPU has AVX2.
            return unsafe { lines.write_avx2::<CN>(pair, len) };
        }
        lines.write::<CN>(pair, len)
    })
}
