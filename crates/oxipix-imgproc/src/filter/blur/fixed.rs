//! Small symmetric windows (up to 9 taps) in 16-bit fixed point, all taps summed in one pass.
//!
//! The weights add up to 256, so a window of 8-bit values plus the rounding term fits in 16 bits and the
//! compiler vectorises one output byte per lane. Only the rows that the vertical pass still needs are kept, in
//! a ring per band, instead of a whole intermediate picture. The results equal the general separable path.
//! Windows of 11 to 33 taps go to the same kernel with the number of taps known at run time (see `wide`).

use super::wide;
use crate::bands::{OutBuf, filled, for_each_band, for_each_band_within_limit};
use crate::filter::simd::fill_window_rows;
use crate::rows::{PARALLEL_MIN_ELEMENTS, clamp_row};
use image::{ImageBuffer, Pixel};

/// Rows that are handed out together, so that the rows two bands filter twice stay a small share.
const BAND_ROWS: usize = 16;

/// The threads that a blur may use on Apple targets with `apple-pool`. Elsewhere both mean the caller's rayon pool.
#[derive(Clone, Copy)]
pub(super) enum Threads {
    /// Those of [`for_each_band`], so that a blur shares the worker pool of the kernels that call it (Canny) instead of
    /// waking a second pool next to it.
    Shared,
    /// Those of [`for_each_band_within_limit`].
    WithinLimit,
}

/// The picture blurred by the symmetric `weights`, or `None` when the window is not one of 3, 5, 7 or 9 taps.
///
/// As soon as a row is blurred, while it is still in the cache, `finish` gets the same row of `image` and the blurred
/// one, which it may change.
pub(super) fn blur<P, F>(
    image: &ImageBuffer<P, Vec<u8>>,
    weights: &[u16],
    threads: Threads,
    finish: &F,
) -> Option<ImageBuffer<P, Vec<u8>>>
where
    P: Pixel<Subpixel = u8>,
    F: Fn(&[u8], &mut [u8]) + Sync,
{
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return takes(weights.len()).then(|| image.clone());
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let row_len = w as usize * channels;
    let raw = &image.as_raw()[..row_len * h as usize];
    let out = blur_bytes(raw, (row_len, channels), weights, threads, finish)?;
    Some(ImageBuffer::from_raw(w, h, out).expect("same length as the input buffer"))
}

/// Whether [`blur_bytes`] has a kernel for a window of `taps` weights.
fn takes(taps: usize) -> bool {
    matches!(taps, 3 | 5 | 7 | 9) || wide::takes(taps)
}

/// [`blur`] on the bytes of a picture that has rows and columns: nothing here depends on the pixel type.
pub(super) fn blur_bytes<F: Fn(&[u8], &mut [u8]) + Sync>(
    raw: &[u8],
    shape: (usize, usize),
    weights: &[u16],
    threads: Threads,
    finish: &F,
) -> Option<Vec<u8>> {
    let kernel = match weights.len() {
        3 => windowed::<3, F>,
        5 => windowed::<5, F>,
        7 => windowed::<7, F>,
        9 => windowed::<9, F>,
        taps if wide::takes(taps) => {
            return Some(wide::blur_bytes(raw, shape, weights, threads, finish));
        }
        _ => return None,
    };
    Some(kernel(raw, shape, weights, threads, finish))
}

/// `raw` filtered with a window of `N` taps, one band of rows at a time.
fn windowed<const N: usize, F: Fn(&[u8], &mut [u8]) + Sync>(
    raw: &[u8],
    (row_len, channels): (usize, usize),
    weights: &[u16],
    threads: Threads,
    finish: &F,
) -> Vec<u8> {
    let window = Window::<N, F> {
        raw,
        row_len,
        channels,
        weights: std::array::from_fn(|t| weights[t]),
        finish,
    };
    filled(raw.len(), |out| {
        fill_bands(
            threads,
            PARALLEL_MIN_ELEMENTS,
            out,
            row_len * BAND_ROWS,
            &|unit, band| window.fill(unit, band),
        )
    })
}

/// [`blur_bytes`] into `out`, which has the length of `raw`. `false`, with `out` as it was, when the window is not
/// one of 3, 5, 7 or 9 taps.
pub(super) fn blur_bytes_into(
    raw: &[u8],
    shape: (usize, usize),
    weights: &[u16],
    out: &mut [u8],
) -> bool {
    let kernel = match weights.len() {
        3 => windowed_into::<3>,
        5 => windowed_into::<5>,
        7 => windowed_into::<7>,
        9 => windowed_into::<9>,
        taps if wide::takes(taps) => wide::blur_bytes_into,
        _ => return false,
    };
    kernel(raw, shape, weights, out);
    true
}

/// `raw` filtered with a window of `N` taps into the bytes of an existing picture. The bands are those of a new
/// picture: each is cleared by the thread that takes it and then filtered, so every byte of `out` is written.
fn windowed_into<const N: usize>(
    raw: &[u8],
    (row_len, channels): (usize, usize),
    weights: &[u16],
    out: &mut [u8],
) {
    let nothing = |_: &[u8], _: &mut [u8]| {};
    let window = Window::<N, _> {
        raw,
        row_len,
        channels,
        weights: std::array::from_fn(|t| weights[t]),
        finish: &nothing,
    };
    let (ptr, len) = (out.as_mut_ptr(), out.len());
    // SAFETY: `out` is borrowed mutably for the whole call, so its `len` bytes are writable and nothing else
    // refers to them.
    let bytes = unsafe { OutBuf::from_raw_parts_mut(ptr, len) };
    let _ = fill_bands(
        Threads::Shared,
        PARALLEL_MIN_ELEMENTS,
        bytes,
        row_len * BAND_ROWS,
        &|unit, band| window.fill(unit, band),
    );
}

/// Calls `work(k, band)` on bands of `out` that start at `k * unit`, on one thread below `threshold` bytes.
pub(super) fn fill_bands<'a>(
    threads: Threads,
    threshold: usize,
    out: OutBuf<'a>,
    unit: usize,
    work: &(dyn for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync),
) -> &'a mut [u8] {
    match threads {
        Threads::Shared => for_each_band(threshold, out, unit, work),
        Threads::WithinLimit => for_each_band_within_limit(threshold, out, unit, work),
    }
}

/// What every band reads.
pub(in crate::filter) struct Window<'a, const N: usize, F> {
    raw: &'a [u8],
    row_len: usize,
    channels: usize,
    weights: [u16; N],
    finish: &'a F,
}

impl<const N: usize, F: Fn(&[u8], &mut [u8])> Window<'_, N, F> {
    /// Clears the band that starts at row `unit * BAND_ROWS` and fills it.
    fn fill<'b>(&self, unit: usize, band: OutBuf<'b>) -> &'b mut [u8] {
        band.fill_zeroed(|band| fill_window_rows(self, unit * BAND_ROWS, band))
    }

    /// The rows of `band`, which starts at row `first`.
    #[inline(always)]
    pub(in crate::filter) fn rows(&self, first: usize, band: &mut [u8]) {
        let (raw, row_len, weights) = (self.raw, self.row_len, self.weights);
        let height = raw.len() / row_len;
        let source = |y: usize| &raw[y * row_len..][..row_len];
        // Horizontally filtered rows; row `y` sits in slot `y % N`.
        let mut ring = vec![0u8; N * row_len];
        let mut next = first.saturating_sub(N / 2);
        for (k, dst) in band.chunks_exact_mut(row_len).enumerate() {
            let y = first + k;
            while next <= (y + N / 2).min(height - 1) {
                let slot = &mut ring[(next % N) * row_len..][..row_len];
                horizontal(source(next), self.channels, &weights, slot);
                next += 1;
            }
            let rows = std::array::from_fn(|t| {
                let row = clamp_row(y, t as isize - (N / 2) as isize, height);
                &ring[(row % N) * row_len..][..row_len]
            });
            combine(rows, &weights, dst);
            (self.finish)(source(y), dst);
        }
    }
}

/// Output bytes that [`combine`] computes together: two AVX2 vectors of 16-bit sums.
const BLOCK: usize = 32;

/// `out[i] = (sum of weights[t] * rows[t][i] + 128) >> 8`.
///
/// The bytes after the last whole block are one more block, which ends with the row and repeats some bytes, so no byte of a
/// row of at least [`BLOCK`] bytes is computed on its own.
#[inline(always)]
fn combine<const N: usize>(mut rows: [&[u8]; N], weights: &[u16; N], out: &mut [u8]) {
    let n = out.len();
    // The same length for all, so that one bounds check per block does for all. Not `map`: the compiler may leave it as a
    // call, and then knows nothing about the lengths.
    for row in &mut rows {
        *row = &row[..n];
    }
    let Some(last) = n.checked_sub(BLOCK) else {
        return weigh(&rows, 0, weights, out);
    };
    let mut at = 0;
    while at < last {
        weigh(&rows, at, weights, &mut out[at..][..BLOCK]);
        at += BLOCK;
    }
    weigh(&rows, last, weights, &mut out[last..][..BLOCK]);
}

/// [`combine`] for at most [`BLOCK`] bytes from byte `at`, adding the two taps that share a weight first.
///
/// The sums are kept aside: the compiler then knows that writing them changes neither the rows nor the weights.
#[inline(always)]
fn weigh<const N: usize>(rows: &[&[u8]; N], at: usize, weights: &[u16; N], out: &mut [u8]) {
    let n = out.len();
    let mut sums = [0u16; BLOCK];
    let sums = &mut sums[..n];
    for (sum, &v) in sums.iter_mut().zip(&rows[N / 2][at..][..n]) {
        *sum = weights[N / 2].wrapping_mul(v.into()).wrapping_add(128);
    }
    for t in 0..N / 2 {
        let pairs = rows[t][at..][..n].iter().zip(&rows[N - 1 - t][at..][..n]);
        for (sum, (&a, &b)) in sums.iter_mut().zip(pairs) {
            let pair = u16::from(a) + u16::from(b);
            *sum = sum.wrapping_add(weights[t].wrapping_mul(pair));
        }
    }
    for (o, sum) in out.iter_mut().zip(sums) {
        *o = (*sum >> 8) as u8;
    }
}

/// The horizontal pass of one row: the columns whose window is inside the row run through [`combine`] on
/// shifted views of it, and the `N / 2` pixels at each end repeat the edge pixel.
#[inline(always)]
fn horizontal<const N: usize>(src: &[u8], channels: usize, weights: &[u16; N], out: &mut [u8]) {
    let len = src.len();
    let border = (N / 2 * channels).min(len);
    let end = len.saturating_sub(border).max(border);
    if end > border {
        let rows = std::array::from_fn(|t| &src[t * channels..]);
        combine(rows, weights, &mut out[border..end]);
    }
    let last = len / channels - 1;
    for i in (0..border).chain(end..len) {
        let (pixel, channel) = (i / channels, i % channels);
        let taps = weights.iter().enumerate().map(|(t, weight)| {
            let from = clamp_row(pixel, t as isize - (N / 2) as isize, last + 1);
            weight.wrapping_mul(src[from * channels + channel].into())
        });
        out[i] = (taps.fold(128u16, u16::wrapping_add) >> 8) as u8;
    }
}
