//! Symmetric windows of 11 to 33 taps in 16-bit fixed point: the kernel of [`super::fixed`] with the number of taps
//! known only at run time.
//!
//! One pass, as `cv::GaussianBlur` makes it for 8-bit pictures: each band keeps a ring of the horizontally filtered
//! rows its vertical pass still needs, and the two taps that share a weight are added before the one multiply. The
//! weights add up to 256, so the sums fit in 16 bits whatever the number of taps. The results equal the general
//! separable path. The sums themselves are the vector code of `filter::simd::taps`.

use super::fixed::{Threads, fill_bands};
use crate::bands::{OutBuf, filled, pool_threads, splits};
use crate::filter::simd::{Lanes, MAX_PAIRS, Weights, fill_wide_rows};
use crate::rows::{PARALLEL_MIN_ELEMENTS, clamp_row};

/// The widest window of this kernel. A band filters the `taps - 1` rows around it a second time, so its bands
/// are at least two windows high; beyond this an ordinary picture would have no bands left to share out.
const MAX_TAPS: usize = 2 * MAX_PAIRS + 1;

/// Bands that each thread gets. `cv::GaussianBlur` makes one stripe for each thread; with two, a thread that
/// starts late or runs on a slower core leaves less to wait for.
const BANDS_PER_THREAD: usize = 2;

/// Whether a window of `taps` weights is one of this kernel.
pub(super) fn takes(taps: usize) -> bool {
    taps % 2 == 1 && (11..=MAX_TAPS).contains(&taps)
}

/// What a row gets once it is blurred: the same row of the source and the blurred one.
type Finish<'a> = &'a (dyn Fn(&[u8], &mut [u8]) + Sync);

/// What every band reads.
pub(in crate::filter) struct Wide<'a> {
    raw: &'a [u8],
    row_len: usize,
    channels: usize,
    weights: &'a [u16],
    finish: Finish<'a>,
}

/// `raw` filtered with the window `weights` into a new picture.
pub(super) fn blur_bytes(
    raw: &[u8],
    (row_len, channels): (usize, usize),
    weights: &[u16],
    threads: Threads,
    finish: Finish<'_>,
) -> Vec<u8> {
    let wide = Wide {
        raw,
        row_len,
        channels,
        weights,
        finish,
    };
    filled(raw.len(), |out| wide.share(threads, out))
}

/// `raw` filtered with the window `weights` into `out`, which has its length. Every byte of `out` is written.
pub(super) fn blur_bytes_into(
    raw: &[u8],
    (row_len, channels): (usize, usize),
    weights: &[u16],
    out: &mut [u8],
) {
    let wide = Wide {
        raw,
        row_len,
        channels,
        weights,
        finish: &|_, _| {},
    };
    let _ = wide.share(Threads::Shared, fresh(out));
}

/// `bytes` as a destination of which every byte is written again.
fn fresh(bytes: &mut [u8]) -> OutBuf<'_> {
    let (ptr, len) = (bytes.as_mut_ptr(), bytes.len());
    // SAFETY: `bytes` is borrowed mutably for as long as the destination lives, so its `len` bytes are writable
    // and nothing else refers to them.
    unsafe { OutBuf::from_raw_parts_mut(ptr, len) }
}

impl Wide<'_> {
    /// Output bytes from which the bands go to more than one thread. A wider window is more work for every
    /// byte, so a smaller picture is shared out: the threshold of a window of 5 taps, divided by what this one
    /// costs more.
    fn threshold(&self) -> usize {
        PARALLEL_MIN_ELEMENTS * 5 / self.weights.len()
    }

    /// Rows that are handed out together: all of them on one thread, and otherwise [`BANDS_PER_THREAD`] bands
    /// for each thread, of at least two windows. Every band filters `taps - 1` rows of its neighbours again,
    /// so its height is what keeps that share small.
    fn band_rows(&self, len: usize) -> usize {
        let shared = splits(self.threshold(), len);
        let bands = [1, BANDS_PER_THREAD * threads()][usize::from(shared)];
        (len / self.row_len)
            .div_ceil(bands)
            .max(2 * self.weights.len())
    }

    /// Fills `out` band by band.
    fn share<'b>(&self, threads: Threads, out: OutBuf<'b>) -> &'b mut [u8] {
        let rows = self.band_rows(out.len());
        fill_bands(
            threads,
            self.threshold(),
            out,
            self.row_len * rows,
            &|unit, band| fill_wide_rows(self, unit * rows, band),
        )
    }

    /// The rows of `band`, which starts at row `first`, with the instructions of `L`. Every byte of the band is
    /// written.
    ///
    /// # Safety
    ///
    /// The CPU must have the instructions of `L`.
    #[inline(always)]
    pub(in crate::filter) unsafe fn rows<'b, L: Lanes>(
        &self,
        first: usize,
        mut band: OutBuf<'b>,
    ) -> &'b mut [u8] {
        let (raw, row_len, taps) = (self.raw, self.row_len, self.weights.len());
        let (height, border) = (raw.len() / row_len, taps / 2 * self.channels);
        assert!(band.len().is_multiple_of(row_len), "a band is whole rows");
        let source = |y: usize| &raw[y * row_len..][..row_len];
        // SAFETY: the caller's contract.
        let weights = unsafe { Weights::<L>::new(self.weights) };
        // Where each tap of the horizontal pass starts in a row with its ends repeated, and of the vertical
        // pass in the ring.
        let across: Vec<usize> = (0..taps).map(|t| t * self.channels).collect();
        let mut down = vec![0; taps];
        let mut padded = vec![0u8; row_len + 2 * border];
        // Horizontally filtered rows; row `y` sits in slot `y % taps`. `next` is the first row that is not
        // in it yet.
        let mut ring = vec![0u8; taps * row_len];
        let mut next = Slot::of(first.saturating_sub(taps / 2), taps);
        let (to, rows) = (band.as_mut_ptr(), band.len() / row_len);
        // A loop, and no closure for the rows: one that is not inlined is compiled without the instructions of
        // `L`.
        for k in 0..rows {
            let y = first + k;
            // SAFETY: row `k` of the band, which nothing else refers to while the band is borrowed.
            let row = unsafe { OutBuf::from_raw_parts_mut(to.add(k * row_len), row_len) };
            while next.row <= (y + taps / 2).min(height - 1) {
                pad(source(next.row), self.channels, &mut padded);
                let slot = &mut ring[next.slot * row_len..][..row_len];
                weights.combine(&padded, &across, fresh(slot));
                next = next.after(taps);
            }
            // From the last row of the window, which is the last one filtered, up to its first row; a window
            // that reaches past the picture repeats the first or the last row.
            let mut at = next;
            for (t, start) in down.iter_mut().enumerate().rev() {
                let wanted = clamp_row(y, t as isize - (taps / 2) as isize, height);
                while at.row > wanted {
                    at = at.before(taps);
                }
                *start = at.slot * row_len;
            }
            let dst = weights.combine(&ring, &down, row);
            (self.finish)(source(y), dst);
        }
        // SAFETY: the loop wrote every row of the band, which is whole rows.
        unsafe { band.assume_init() }
    }
}

/// A row and its slot in a ring of `taps` rows, `row % taps`, kept without a division for every row.
#[derive(Clone, Copy)]
struct Slot {
    row: usize,
    slot: usize,
}

impl Slot {
    fn of(row: usize, taps: usize) -> Self {
        let slot = row % taps;
        Self { row, slot }
    }

    /// The row after this one.
    fn after(self, taps: usize) -> Self {
        let slot = if self.slot + 1 == taps {
            0
        } else {
            self.slot + 1
        };
        Self {
            row: self.row + 1,
            slot,
        }
    }

    /// The row before this one.
    fn before(self, taps: usize) -> Self {
        let slot = self.slot.checked_sub(1).unwrap_or(taps - 1);
        Self {
            row: self.row - 1,
            slot,
        }
    }
}

/// `row` in the middle of `padded`, with its first pixel repeated over the bytes before it and its last pixel
/// over the bytes after it.
fn pad(row: &[u8], channels: usize, padded: &mut [u8]) {
    let border = (padded.len() - row.len()) / 2;
    padded[border..][..row.len()].copy_from_slice(row);
    for i in (0..border).rev() {
        padded[i] = padded[i + channels];
    }
    for i in border + row.len()..padded.len() {
        padded[i] = padded[i - channels];
    }
}

/// The threads that the bands of a picture go to: those of the caller's pool, and otherwise the machine's. Only
/// a thread that is already in a pool asks rayon, because the question starts the global pool.
fn threads() -> usize {
    #[cfg(feature = "parallel")]
    if crate::rows::on_pool_thread() {
        return rayon::current_num_threads();
    }
    pool_threads()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::blur::{gaussian_weights, separable_bytes};
    use crate::filter::simd::wide_rows_versions;
    use rstest::rstest;

    /// Bytes without a pattern, with runs of the largest value among them.
    /// The blur alone: a row stays as the kernel wrote it.
    fn nothing(_: &[u8], _: &mut [u8]) {}

    fn bytes(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| match i / 97 % 3 {
                0 => 255,
                _ => (i.wrapping_mul(2_654_435_761) >> 13) as u8,
            })
            .collect()
    }

    /// Every version of the rows that this CPU runs gives the bytes of the general path, for one band and for
    /// two that meet at any row, in rows shorter and longer than a step of each version.
    #[rstest]
    fn every_version_equals_the_general_path(
        #[values(5, 6, 11, 16)] radius: u32,
        #[values(0.1, 2.5, 9.0)] sigma: f32,
        #[values((1, 1, 1), (2, 7, 1), (5, 3, 3), (37, 41, 1), (40, 9, 4), (72, 90, 2), (129, 70, 3))]
        (width, height, channels): (usize, usize, usize),
    ) {
        let row_len = width * channels;
        let raw = bytes(row_len * height);
        let weights = gaussian_weights(sigma, radius);
        let want = separable_bytes(&raw, (row_len, channels), &weights);
        let wide = Wide {
            raw: &raw,
            row_len,
            channels,
            weights: &weights,
            finish: &nothing,
        };
        for rows in wide_rows_versions() {
            for cut in [0, 1, height / 2] {
                let mut out = vec![7; raw.len()];
                let (top, bottom) = out.split_at_mut(cut * row_len);
                rows(&wide, 0, fresh(top));
                rows(&wide, cut, fresh(bottom));
                assert_eq!(out, want, "bands that meet at row {cut}");
            }
        }
    }

    #[rstest]
    #[case(11, 37)]
    #[case(11, 2000)]
    #[case(33, 2000)]
    fn bands_are_at_least_two_windows_and_one_below_the_threshold(
        #[case] taps: usize,
        #[case] height: usize,
    ) {
        let wide = Wide {
            raw: &[],
            row_len: 3000,
            channels: 3,
            weights: &vec![0; taps],
            finish: &nothing,
        };
        let rows = wide.band_rows(3000 * height);
        assert!((2 * taps..=height.max(2 * taps)).contains(&rows));
        assert_eq!(wide.band_rows(3000), 2 * taps);
        // 2100 bytes are below the threshold of every window and of every system (macOS raises it to 2^18).
        let narrow = Wide {
            row_len: 30,
            ..wide
        };
        assert!(30 * 70 < narrow.threshold());
        assert_eq!(narrow.band_rows(30 * 70), 70);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn a_blur_inside_a_pool_equals_the_general_path() {
        let (raw, weights) = (bytes(700 * 3 * 500), gaussian_weights(2.5, 5));
        let want = separable_bytes(&raw, (2100, 3), &weights);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("a pool");
        let got = pool.install(|| blur_bytes(&raw, (2100, 3), &weights, Threads::Shared, &nothing));
        assert_eq!(got, want);
        assert_eq!(pool.install(threads), 3);
    }
}
