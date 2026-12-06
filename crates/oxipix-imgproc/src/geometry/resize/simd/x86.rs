//! x86_64 versions of the row kernels, chosen at run time.
//!
//! The Kleidi kernels are plain safe loops compiled with AVX2 enabled. The kernels of the generic (`Portable`)
//! mode and of the shrink by two are written with intrinsics: SSE2 (the x86_64 baseline) where that is enough,
//! AVX2 where a gather or 256-bit integer shuffles pay.

use crate::geometry::resize::average_scalar;
use crate::geometry::resize::generic::{self, Columns};
use crate::geometry::resize::kleidi::{blend_scalar, gather_scalar, upscale_columns_scalar};
use crate::geometry::resize::plan::Plan;
use core::arch::x86_64::*;

/// Whether the CPU runs AVX2.
fn avx2() -> bool {
    is_x86_feature_detected!("avx2")
}

/// Defines a safe function that runs `$avx2` (a function compiled for AVX2) when the CPU has it, else `$scalar`.
macro_rules! dispatch {
    ($(#[$doc:meta])* $name:ident, $avx2:path, $scalar:path, ($($arg:ident: $ty:ty),*)) => {
        $(#[$doc])*
        pub(crate) fn $name($($arg: $ty),*) {
            // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2.
            let run: fn($($ty),*) = if avx2() { |$($arg),*| unsafe { $avx2($($arg),*) } } else { $scalar };
            run($($arg),*)
        }
    };
}

/// Defines a safe function that runs `$scalar` compiled for AVX2 when the CPU has it.
macro_rules! with_avx2 {
    ($(#[$doc:meta])* $name:ident, $inner:ident, $scalar:path, ($($arg:ident: $ty:ty),*)) => {
        #[target_feature(enable = "avx2")]
        fn $inner($($arg: $ty),*) {
            $scalar($($arg),*)
        }
        dispatch!($(#[$doc])* $name, $inner, $scalar, ($($arg: $ty),*));
    };
}

with_avx2!(
    /// AVX2 [`super::blend_rows`].
    blend_rows, blend_rows_avx2, blend_scalar, (a: &[u8], b: &[u8], w: u16, out: &mut [u8])
);
with_avx2!(
    /// AVX2 [`super::upscale_columns`].
    upscale_columns, upscale_columns_avx2, upscale_columns_scalar, (v: &[u16], factor: usize, out: &mut [u8])
);
with_avx2!(
    /// AVX2 [`super::gather_row`].
    gather_row, gather_row_avx2, gather_scalar, (row: &[u8], plan: &Plan, out: &mut [u8])
);
/// [`super::upscale_row`]: two passes, each compiled for AVX2.
pub(crate) use super::upscale_row_two_pass as upscale_row;

dispatch!(
    /// AVX2 [`super::average_rows`].
    average_rows, average_rows_avx2, average_scalar, (top: &[u8], bottom: &[u8], channels: usize, out: &mut [u8])
);
dispatch!(
    /// AVX2 [`super::blend_generic`].
    blend_generic, blend_generic_avx2, generic::blend_scalar, (top: &[i16], bottom: &[i16], weights: (i32, i32), out: &mut [u8])
);

/// [`super::average_rows`] for the channel count of the rows.
#[target_feature(enable = "avx2")]
fn average_rows_avx2(top: &[u8], bottom: &[u8], channels: usize, out: &mut [u8]) {
    match channels {
        1 => average_gray(top, bottom, out),
        3 => average_rgb(top, bottom, out),
        4 => average_rgba(top, bottom, out),
        _ => average_scalar(top, bottom, channels, out),
    }
}

/// `(t + b + 2) >> 2` of four row sums, as bytes: `a` and `b` hold 16 sums each.
#[inline]
#[target_feature(enable = "avx2")]
fn quarter(sum_a: __m256i, sum_b: __m256i) -> __m256i {
    let two = _mm256_set1_epi16(2);
    let a = _mm256_srli_epi16::<2>(_mm256_add_epi16(sum_a, two));
    let b = _mm256_srli_epi16::<2>(_mm256_add_epi16(sum_b, two));
    // `packus` works inside each 128-bit lane: undo the interleaving of the lanes.
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(a, b))
}

/// Thirty-two output pixels from 64 source pixels of each row: adjacent bytes are added with `maddubs`.
#[target_feature(enable = "avx2")]
fn average_gray(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    let ones = _mm256_set1_epi8(1);
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 64, 32>((top, bottom), out) {
        // SAFETY: `t` and `b` are 64 bytes (two unaligned 32-byte loads each) and `o` is 32 bytes.
        unsafe {
            let load = |p: &[u8; 64], at: usize| _mm256_loadu_si256(p.as_ptr().add(at).cast());
            let sum = |at: usize| {
                _mm256_add_epi16(
                    _mm256_maddubs_epi16(load(t, at), ones),
                    _mm256_maddubs_epi16(load(b, at), ones),
                )
            };
            _mm256_storeu_si256(o.as_mut_ptr().cast(), quarter(sum(0), sum(32)));
        }
        done += 32;
    }
    average_scalar(&top[2 * done..], &bottom[2 * done..], 1, &mut out[done..]);
}

/// Sixteen output pixels from 32 source pixels of each row (four-byte pixels): the even and the odd pixels of
/// each 128-bit lane are moved to its two halves, widened and added.
#[target_feature(enable = "avx2")]
fn average_rgba(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    // Pixel order inside a lane: 0 2 1 3.
    let pick = _mm256_setr_epi8(
        0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7,
        12, 13, 14, 15,
    );
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 64, 32>((top, bottom), out) {
        // SAFETY: `t` and `b` are 64 bytes (two unaligned 32-byte loads each) and `o` is 32 bytes.
        unsafe {
            let zero = _mm256_setzero_si256();
            let sum = |at: usize| {
                let widen = |p: &[u8; 64]| {
                    let v =
                        _mm256_shuffle_epi8(_mm256_loadu_si256(p.as_ptr().add(at).cast()), pick);
                    _mm256_add_epi16(_mm256_unpacklo_epi8(v, zero), _mm256_unpackhi_epi8(v, zero))
                };
                _mm256_add_epi16(widen(t), widen(b))
            };
            _mm256_storeu_si256(o.as_mut_ptr().cast(), quarter(sum(0), sum(32)));
        }
        done += 32;
    }
    average_scalar(&top[2 * done..], &bottom[2 * done..], 4, &mut out[done..]);
}

/// Four output pixels (12 bytes) per step from 8 source pixels (24 bytes) of each row, as two 128-bit lanes
/// that each read 16 bytes (4 pixels). The two stores of 8 bytes overlap: the second replaces the first's
/// two spare bytes.
#[target_feature(enable = "avx2")]
fn average_rgb(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    // Pixels 0 and 2 to the low half of the lane, 1 and 3 to the high half (two spare bytes in each).
    let pick = _mm256_setr_epi8(
        0, 1, 2, 6, 7, 8, -1, -1, 3, 4, 5, 9, 10, 11, -1, -1, 0, 1, 2, 6, 7, 8, -1, -1, 3, 4, 5, 9,
        10, 11, -1, -1,
    );
    // A step reads 28 bytes of each source row (advancing by 24) and writes 14 bytes (advancing by 12).
    let steps = |len: usize, window: usize, advance: usize| {
        (len + advance).saturating_sub(window) / advance
    };
    let count = steps(out.len(), 14, 12)
        .min(steps(top.len(), 28, 24))
        .min(steps(bottom.len(), 28, 24));
    for i in 0..count {
        let (o, t, b) = (
            &mut out[12 * i..][..14],
            &top[24 * i..][..28],
            &bottom[24 * i..][..28],
        );
        // SAFETY: `t` and `b` hold the 28 bytes loaded (two unaligned 16-byte loads, 12 bytes apart) and `o`
        // the 14 bytes of the two stores (6 bytes apart, 8 bytes each).
        unsafe {
            let zero = _mm256_setzero_si256();
            let widen = |p: &[u8]| {
                let lanes = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_loadu_si128(p.as_ptr().cast())),
                    _mm_loadu_si128(p.as_ptr().add(12).cast()),
                );
                let v = _mm256_shuffle_epi8(lanes, pick);
                _mm256_add_epi16(_mm256_unpacklo_epi8(v, zero), _mm256_unpackhi_epi8(v, zero))
            };
            let two = _mm256_set1_epi16(2);
            let sum = _mm256_add_epi16(_mm256_add_epi16(widen(t), widen(b)), two);
            let bytes = _mm256_packus_epi16(_mm256_srli_epi16::<2>(sum), zero);
            _mm_storel_epi64(o.as_mut_ptr().cast(), _mm256_castsi256_si128(bytes));
            _mm_storel_epi64(
                o.as_mut_ptr().add(6).cast(),
                _mm256_extracti128_si256::<1>(bytes),
            );
        }
    }
    let done = 12 * count;
    average_scalar(&top[2 * done..], &bottom[2 * done..], 3, &mut out[done..]);
}

/// [`super::blend_generic`] on 32 values per step: `mulhi` is `(w * v) >> 16` for weights of at most 2048.
#[target_feature(enable = "avx2")]
fn blend_generic_avx2(top: &[i16], bottom: &[i16], (b0, b1): (i32, i32), out: &mut [u8]) {
    let (w0, w1) = (_mm256_set1_epi16(b0 as i16), _mm256_set1_epi16(b1 as i16));
    let two = _mm256_set1_epi16(2);
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 32, 32>((top, bottom), out) {
        // SAFETY: `t` and `b` are 32 values (64 bytes: two unaligned 32-byte loads each) and `o` 32 bytes.
        unsafe {
            let half = |at: usize| {
                let load = |p: &[i16; 32]| _mm256_loadu_si256(p.as_ptr().add(at).cast());
                let sum = _mm256_add_epi16(
                    _mm256_mulhi_epi16(load(t), w0),
                    _mm256_mulhi_epi16(load(b), w1),
                );
                _mm256_srai_epi16::<2>(_mm256_add_epi16(sum, two))
            };
            let bytes = _mm256_packus_epi16(half(0), half(16));
            _mm256_storeu_si256(
                o.as_mut_ptr().cast(),
                _mm256_permute4x64_epi64::<0xD8>(bytes),
            );
        }
        done += 32;
    }
    generic::blend_scalar(&top[done..], &bottom[done..], (b0, b1), &mut out[done..]);
}

/// [`super::horizontal`]: SSE2 for three and four channels (one pixel per step), a gather for one.
pub(crate) fn horizontal(line: &[u8], columns: &Columns, channels: usize, out: &mut [i16]) {
    match channels {
        1 => horizontal_gray(line, columns, out),
        3 => horizontal_rgb(line, columns, out),
        4 => horizontal_rgba(line, columns, out),
        _ => generic::horizontal_scalar(line, columns, 0, channels, out),
    }
}

dispatch!(
    /// One-channel [`horizontal`].
    horizontal_gray, horizontal_gray_avx2, horizontal_gray_scalar, (line: &[u8], columns: &Columns, out: &mut [i16])
);

/// [`horizontal_gray_avx2`] on CPUs without AVX2.
fn horizontal_gray_scalar(line: &[u8], columns: &Columns, out: &mut [i16]) {
    generic::horizontal_scalar(line, columns, 0, 1, out);
}

/// Eight pixels per step: a gather of the four bytes at each left pixel, whose first two bytes are the two
/// neighbours, then a multiply-add with the packed weights.
#[target_feature(enable = "avx2")]
fn horizontal_gray_avx2(line: &[u8], columns: &Columns, out: &mut [i16]) {
    // The gather reads four bytes at each index: stop before the pixels whose window leaves the row.
    let safe = columns
        .index
        .partition_point(|i| *i as usize + 4 <= line.len());
    let to_lanes = _mm256_setr_epi8(
        0, -1, 1, -1, 4, -1, 5, -1, 8, -1, 9, -1, 12, -1, 13, -1, 0, -1, 1, -1, 4, -1, 5, -1, 8,
        -1, 9, -1, 12, -1, 13, -1,
    );
    let mut done = 0;
    for ((o, index), pair) in out
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .zip(columns.index[..safe].as_chunks::<8>().0)
        .zip(columns.pair.as_chunks::<8>().0)
    {
        // SAFETY: every index of this group is below `safe`, so its four bytes lie in `line`; `index` and
        // `pair` are 8 values each (the extents of the loads) and `o` 8 values (the store).
        unsafe {
            let at = _mm256_loadu_si256(index.as_ptr().cast());
            let raw = _mm256_i32gather_epi32::<1>(line.as_ptr().cast(), at);
            let neighbours = _mm256_shuffle_epi8(raw, to_lanes);
            let weights = _mm256_loadu_si256(pair.as_ptr().cast());
            let wide = _mm256_srai_epi32::<4>(_mm256_madd_epi16(neighbours, weights));
            let packed = _mm256_packs_epi32(wide, wide);
            let ordered = _mm256_permute4x64_epi64::<0x08>(packed);
            _mm_storeu_si128(o.as_mut_ptr().cast(), _mm256_castsi256_si128(ordered));
        }
        done += 8;
    }
    generic::horizontal_scalar(line, columns, done, 1, out);
}

/// Two pixels blended: `(left * w0 + right * w1) >> 4` of the four bytes at each of `left` and `right`
/// (`[first pixel, second pixel]`) as 16-bit values, four per pixel.
///
/// # Safety
///
/// Each of the four pointers must be readable for four bytes.
#[inline(always)]
unsafe fn blend_pair(left: [*const u8; 2], right: [*const u8; 2], pair: [u32; 2]) -> __m128i {
    // SAFETY: the caller guarantees four readable bytes at each pointer; SSE2 is the x86_64 baseline.
    unsafe {
        let load = |p: *const u8| _mm_cvtsi32_si128(p.cast::<i32>().read_unaligned());
        let l = _mm_unpacklo_epi32(load(left[0]), load(left[1]));
        let r = _mm_unpacklo_epi32(load(right[0]), load(right[1]));
        // [l0 r0 l1 r1 ...] per channel and pixel, widened to 16 bits: the first pixel, then the second.
        let both = _mm_unpacklo_epi8(l, r);
        let zero = _mm_setzero_si128();
        let weights = _mm_unpacklo_epi32(
            _mm_cvtsi32_si128(pair[0] as i32),
            _mm_cvtsi32_si128(pair[1] as i32),
        );
        let first = _mm_madd_epi16(
            _mm_unpacklo_epi8(both, zero),
            _mm_shuffle_epi32::<0x00>(weights),
        );
        let second = _mm_madd_epi16(
            _mm_unpackhi_epi8(both, zero),
            _mm_shuffle_epi32::<0x55>(weights),
        );
        _mm_packs_epi32(_mm_srai_epi32::<4>(first), _mm_srai_epi32::<4>(second))
    }
}

/// Three channels: four values are stored per pixel and the next pixel overwrites the fourth.
fn horizontal_rgb(line: &[u8], columns: &Columns, out: &mut [i16]) {
    // Four bytes are read at each pixel and the second one writes four values from its third value on:
    // leave the last pixels to the scalar code.
    let readable = columns
        .right
        .partition_point(|r| *r as usize * 3 + 4 <= line.len());
    let writable = out.len().saturating_sub(4) / 3;
    let pairs = readable.min(writable) / 2;
    for i in 0..pairs {
        let (left, right, pair) = columns.two(i);
        let o = &mut out[6 * i..][..9];
        let at = |p: u32| line.as_ptr().wrapping_add(p as usize * 3);
        // SAFETY: `right * 3 + 4 <= line.len()` for every pixel below `readable`, and `index <= right`;
        // `o` holds the four values stored at its start and at its third value.
        unsafe {
            let v = blend_pair(left.map(at), right.map(at), pair);
            _mm_storel_epi64(o.as_mut_ptr().cast(), v);
            _mm_storel_epi64(o.as_mut_ptr().add(3).cast(), _mm_unpackhi_epi64(v, v));
        }
    }
    generic::horizontal_scalar(line, columns, 2 * pairs, 3, out);
}

/// Four channels: two pixels per step.
fn horizontal_rgba(line: &[u8], columns: &Columns, out: &mut [i16]) {
    let pairs = columns.index.len() / 2;
    for (i, o) in out
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .take(pairs)
        .enumerate()
    {
        let (left, right, pair) = columns.two(i);
        let at = |p: u32| line.as_ptr().wrapping_add(p as usize * 4);
        // SAFETY: `simd::horizontal` checked that the row holds `right + 1` pixels for the rightmost column
        // and the columns ascend (`index <= right`), so each pointer has its four bytes; `o` holds the eight
        // values stored.
        unsafe {
            let v = blend_pair(left.map(at), right.map(at), pair);
            _mm_storeu_si128(o.as_mut_ptr().cast(), v);
        }
    }
    generic::horizontal_scalar(line, columns, 2 * pairs, 4, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::resize::generic::taps;

    #[test]
    fn the_scalar_fallback_of_the_gathering_kernel_matches_the_vector_one() {
        let columns = Columns::new(&taps(61, 50, true), 61);
        let line = crate::testing::noise(61, 1, 9).into_raw();
        let (mut fast, mut slow) = (vec![0; 50], vec![0; 50]);
        horizontal_gray(&line, &columns, &mut fast);
        horizontal_gray_scalar(&line, &columns, &mut slow);
        assert_eq!(fast, slow);
    }
}
