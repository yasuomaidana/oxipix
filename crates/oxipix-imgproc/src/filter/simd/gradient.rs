//! `sobel_x` and `scale_abs`, compiled a second time with AVX2 on x86-64 (the baseline target only has SSE2) and
//! chosen at run time. The bodies are the same safe loops, which the compiler vectorises for either width.
//!
//! The derivative is written into uninitialised memory: zeroing it first cost a fifth of the call.

use crate::rows::{clamp_row, for_each_shared_band};
use std::mem::MaybeUninit;

/// Pixels below which [`sobel_x`] stays on the calling thread.
const SOBEL_PARALLEL_MIN: usize = 1 << 19;

/// `out[x]` is `[-1 0 1]` along each of the three rows, weighted `[1 2 1]`, repeating the edge pixels. Writes
/// every element of `out`.
#[inline(always)]
fn row_of(up: &[u8], row: &[u8], down: &[u8], out: &mut [MaybeUninit<i16>]) {
    let w = row.len();
    let step = |l: u8, r: u8| i16::from(r) - i16::from(l);
    let at = |left: usize, right: usize| {
        let ends = step(up[left], up[right]) + step(down[left], down[right]);
        ends + 2 * step(row[left], row[right])
    };
    out[0].write(at(0, 1.min(w - 1)));
    out[w - 1].write(at(w.saturating_sub(2), w - 1));
    let Some(inner) = w.checked_sub(2) else {
        return;
    };
    let above = up[..inner].iter().zip(&up[2..]);
    let here = row[..inner].iter().zip(&row[2..]);
    let below = down[..inner].iter().zip(&down[2..]);
    for (o, (((a, b), (c, d)), (e, f))) in out[1..=inner].iter_mut().zip(above.zip(here).zip(below))
    {
        o.write(step(*a, *b) + 2 * step(*c, *d) + step(*e, *f));
    }
}

/// The rows of `band`, the first of which is row `first` of the `w` pixels wide picture `raw`.
#[inline(always)]
fn band_portable(raw: &[u8], w: usize, first: usize, band: &mut [MaybeUninit<i16>]) {
    let h = raw.len() / w;
    for (y, out) in (first..).zip(band.chunks_exact_mut(w)) {
        let row = |dy: isize| &raw[clamp_row(y, dy, h) * w..][..w];
        row_of(row(-1), row(0), row(1), out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn band_avx2(raw: &[u8], w: usize, first: usize, band: &mut [MaybeUninit<i16>]) {
    band_portable(raw, w, first, band);
}

type Band = unsafe fn(&[u8], usize, usize, &mut [MaybeUninit<i16>]);
type Magnitudes = unsafe fn(&[i16]) -> Vec<u8>;

/// `avx2` when the CPU has AVX2, else `portable`. Both are values, so that a test run on either kind of CPU leaves
/// no line of the choice unrun.
#[cfg(target_arch = "x86_64")]
fn widest<K>(avx2: K, portable: K) -> K {
    is_x86_feature_detected!("avx2")
        .then_some(avx2)
        .unwrap_or(portable)
}

/// [`band_portable`] with the widest vectors of the CPU.
fn band(raw: &[u8], w: usize, first: usize, out: &mut [MaybeUninit<i16>]) {
    #[cfg(target_arch = "x86_64")]
    let kernel = widest::<Band>(band_avx2, band_portable);
    #[cfg(not(target_arch = "x86_64"))]
    let kernel: Band = band_portable;
    // SAFETY: the only kernel that needs a CPU feature is chosen after detecting it.
    unsafe { kernel(raw, w, first, out) }
}

/// The x derivative of the picture `raw`, `w > 0` pixels wide and at least one row high.
pub(in crate::filter) fn sobel_x(raw: &[u8], w: usize) -> Vec<i16> {
    let len = raw.len();
    assert!(w > 0 && len.is_multiple_of(w), "whole rows");
    let mut data = Vec::with_capacity(len);
    let spare = &mut data.spare_capacity_mut()[..len];
    for_each_shared_band(SOBEL_PARALLEL_MIN, spare, w, |first, rows| {
        band(raw, w, first, rows);
    });
    // SAFETY: the bands cover the `len / w` whole rows of the first `len` elements, and `row_of` writes every
    // element of its row.
    unsafe { data.set_len(len) };
    data
}

#[inline(always)]
fn magnitudes_portable(values: &[i16]) -> Vec<u8> {
    values
        .iter()
        .map(|v| v.unsigned_abs().min(255) as u8)
        .collect()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn magnitudes_avx2(values: &[i16]) -> Vec<u8> {
    magnitudes_portable(values)
}

/// `|v|` saturated to 255 for every value.
pub(in crate::filter) fn magnitudes(values: &[i16]) -> Vec<u8> {
    #[cfg(target_arch = "x86_64")]
    let kernel = widest::<Magnitudes>(magnitudes_avx2, magnitudes_portable);
    #[cfg(not(target_arch = "x86_64"))]
    let kernel: Magnitudes = magnitudes_portable;
    // SAFETY: the only kernel that needs a CPU feature is chosen after detecting it.
    unsafe { kernel(values) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use rstest::rstest;

    /// The portable loops, which a CPU with AVX2 never reaches through the dispatch, give the same values. Widths
    /// around 16 and 32 leave every length of tail behind the vectors.
    #[rstest]
    fn the_portable_and_dispatched_kernels_agree(
        #[values(1, 2, 3, 15, 16, 17, 18, 31, 32, 33, 34, 35, 63, 65, 97)] w: u32,
        #[values(1, 2, 5)] h: u32,
    ) {
        let image = noise(w, h, 29);
        let raw = image.as_raw().as_slice();
        let mut portable = vec![MaybeUninit::new(i16::MIN); raw.len()];
        band_portable(raw, w as usize, 0, &mut portable);
        let got = sobel_x(raw, w as usize);
        // SAFETY: every element was initialised when the vector was made.
        let portable: Vec<i16> = portable
            .iter()
            .map(|v| unsafe { v.assume_init() })
            .collect();
        assert_eq!(got, portable);
        assert_eq!(magnitudes(&got), magnitudes_portable(&got));
    }
}
