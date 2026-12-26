//! Small symmetric windows (up to 9 taps) in 16-bit fixed point, all taps summed in one pass.
//!
//! The weights add up to 256, so a window of 8-bit values plus the rounding term fits in 16 bits and the
//! compiler vectorises one output byte per lane. Only the rows that the vertical pass still needs are kept, in
//! a ring per band, instead of a whole intermediate picture. The results equal the general separable path.

use crate::bands::{OutBuf, filled};
use crate::rows::clamp_row;
use image::{ImageBuffer, Pixel};

/// Rows that are handed out together, so that the rows two bands filter twice stay a small share.
const BAND_ROWS: usize = 16;

/// Output bytes from which the bands go to several threads (the threshold of [`crate::rows`]).
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
const PARALLEL_FROM: usize = 1 << 18;

/// The picture blurred by the symmetric `weights`, or `None` when the window is not one of 3, 5, 7 or 9 taps.
pub(super) fn blur<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    weights: &[u16],
) -> Option<ImageBuffer<P, Vec<u8>>>
where
    P: Pixel<Subpixel = u8>,
{
    let kernel = match weights.len() {
        3 => windowed::<3>,
        5 => windowed::<5>,
        7 => windowed::<7>,
        9 => windowed::<9>,
        _ => return None,
    };
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return Some(image.clone());
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let row_len = w as usize * channels;
    let len = row_len * h as usize;
    let out = filled(len, |out| {
        kernel(&image.as_raw()[..len], (row_len, channels), weights, out)
    });
    Some(ImageBuffer::from_raw(w, h, out).expect("same length as the input buffer"))
}

/// Filters `raw` into `out` with a window of `N` taps, one band of rows at a time.
///
/// On Apple targets with `apple-pool` the bands go to [`crate::bands::for_each_band`], so that they share the
/// worker pool of the kernels that call this one (Canny) instead of waking a second pool next to it.
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
fn windowed<'a, const N: usize>(
    raw: &[u8],
    (row_len, channels): (usize, usize),
    weights: &[u16],
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    let weights: [u16; N] = std::array::from_fn(|t| weights[t]);
    let height = out.len() / row_len;
    crate::bands::for_each_band(PARALLEL_FROM, out, row_len * BAND_ROWS, |unit, band| {
        band.fill_zeroed(|band| {
            filter_rows::<N>(raw, (row_len, channels), &weights, height, unit, band);
        })
    })
}

/// Filters `raw` into `out` with a window of `N` taps, one band of rows at a time, on the rayon pool.
#[cfg(not(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple")))]
fn windowed<'a, const N: usize>(
    raw: &[u8],
    (row_len, channels): (usize, usize),
    weights: &[u16],
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    let weights: [u16; N] = std::array::from_fn(|t| weights[t]);
    let height = out.len() / row_len;
    let rows_of = |unit: usize, band: &mut [u8]| {
        filter_rows::<N>(raw, (row_len, channels), &weights, height, unit, band);
    };
    out.fill_zeroed(|out| hand_out(out, row_len * BAND_ROWS, &rows_of))
}

/// Runs `work` on bands of `unit`-byte units of `out`. A thread of a rayon pool hands them to its peers. Any other
/// caller takes bands itself: on hosted x86_64 runners, handing them all over and sleeping cost more than a small
/// blur when the pool had just finished a shorter kernel.
#[cfg(all(
    target_arch = "x86_64",
    feature = "parallel",
    not(all(feature = "apple-pool", target_vendor = "apple"))
))]
fn hand_out(out: &mut [u8], unit: usize, work: &(dyn Fn(usize, &mut [u8]) + Sync)) {
    if crate::rows::on_pool_thread() {
        crate::rows::for_each_band(out, unit, work);
    } else {
        crate::rows::for_each_shared_band(crate::rows::PARALLEL_MIN_ELEMENTS, out, unit, work);
    }
}

/// [`crate::rows::for_each_band`]: without `parallel` there is nothing to hand out, and off x86_64 a caller outside
/// a pool that takes bands itself was slower.
#[cfg(not(any(
    all(target_arch = "x86_64", feature = "parallel"),
    all(feature = "apple-pool", feature = "parallel", target_vendor = "apple")
)))]
fn hand_out(out: &mut [u8], unit: usize, work: &(dyn Fn(usize, &mut [u8]) + Sync)) {
    crate::rows::for_each_band(out, unit, work);
}

/// The rows of one band, which starts at row `unit * BAND_ROWS`.
fn filter_rows<const N: usize>(
    raw: &[u8],
    (row_len, channels): (usize, usize),
    weights: &[u16; N],
    height: usize,
    unit: usize,
    band: &mut [u8],
) {
    let first = unit * BAND_ROWS;
    // Horizontally filtered rows; row `y` sits in slot `y % N`.
    let mut ring = vec![0u8; N * row_len];
    let mut next = first.saturating_sub(N / 2);
    for (k, dst) in band.chunks_exact_mut(row_len).enumerate() {
        let y = first + k;
        while next <= (y + N / 2).min(height - 1) {
            let slot = &mut ring[(next % N) * row_len..][..row_len];
            horizontal(&raw[next * row_len..][..row_len], channels, weights, slot);
            next += 1;
        }
        let rows = std::array::from_fn(|t| {
            let row = clamp_row(y, t as isize - (N / 2) as isize, height);
            &ring[(row % N) * row_len..][..row_len]
        });
        combine(rows, weights, dst);
    }
}

/// `out[i] = (sum of weights[t] * rows[t][i] + 128) >> 8`, adding the two taps that share a weight first.
#[inline(always)]
fn combine<const N: usize>(rows: [&[u8]; N], weights: &[u16; N], out: &mut [u8]) {
    let n = out.len();
    let rows = rows.map(|row| &row[..n]);
    for (i, o) in out.iter_mut().enumerate() {
        let mut sum = weights[N / 2]
            .wrapping_mul(rows[N / 2][i].into())
            .wrapping_add(128);
        for t in 0..N / 2 {
            let pair = u16::from(rows[t][i]) + u16::from(rows[N - 1 - t][i]);
            sum = sum.wrapping_add(weights[t].wrapping_mul(pair));
        }
        *o = (sum >> 8) as u8;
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
