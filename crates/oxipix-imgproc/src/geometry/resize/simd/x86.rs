//! x86_64 versions of the row kernels, chosen at run time.
//!
//! The Kleidi kernels are plain safe loops compiled with AVX2 enabled. The kernels of the generic (`Portable`)
//! mode and of the shrink by two are written with intrinsics: SSE2 (the x86_64 baseline) where that is enough,
//! AVX2 where a gather or 256-bit integer shuffles pay.

use super::OutBuf;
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
    ($(#[$doc:meta])* $name:ident <$lt:lifetime>, $avx2:path, $scalar:path, ($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        $(#[$doc])*
        pub(crate) fn $name<$lt>($($arg: $ty),*) -> $ret {
            // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2.
            let run: fn($($ty),*) -> $ret = if avx2() { |$($arg),*| unsafe { $avx2($($arg),*) } } else { $scalar };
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
    ($(#[$doc:meta])* $name:ident <$lt:lifetime>, $inner:ident, $scalar:path, ($($arg:ident: $ty:ty),*) -> $ret:ty) => {
        #[target_feature(enable = "avx2")]
        fn $inner<$lt>($($arg: $ty),*) -> $ret {
            $scalar($($arg),*)
        }
        dispatch!($(#[$doc])* $name <$lt>, $inner, $scalar, ($($arg: $ty),*) -> $ret);
    };
}

with_avx2!(
    /// AVX2 [`super::blend_rows`].
    blend_rows <'a>, blend_rows_avx2, blend_scalar, (a: &[u8], b: &[u8], w: u16, out: OutBuf<'a>) -> &'a mut [u8]
);
with_avx2!(
    /// AVX2 [`super::upscale_columns`].
    upscale_columns <'a>, upscale_columns_avx2, upscale_columns_scalar, (v: &[u16], factor: usize, out: OutBuf<'a>) -> &'a mut [u8]
);
with_avx2!(
    /// AVX2 [`super::gather_row`].
    gather_row, gather_row_avx2, gather_scalar, (row: &[u8], plan: &Plan, out: &mut [u8])
);
/// [`super::upscale_row`]: two passes, each compiled for AVX2.
pub(crate) use super::upscale_row_two_pass as upscale_row;

dispatch!(
    /// AVX2 [`super::average_rows`].
    average_rows <'a>, average_rows_avx2, average_scalar, (top: &[u8], bottom: &[u8], channels: usize, out: OutBuf<'a>) -> &'a mut [u8]
);
dispatch!(
    /// AVX2 [`super::blend_generic`].
    blend_generic <'a>, blend_generic_avx2, generic::blend_scalar, (top: &[i16], bottom: &[i16], weights: (i32, i32), out: OutBuf<'a>) -> &'a mut [u8]
);

/// [`super::average_rows`] for the channel count of the rows.
#[target_feature(enable = "avx2")]
fn average_rows_avx2<'a>(
    top: &[u8],
    bottom: &[u8],
    channels: usize,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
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
fn average_gray<'a>(top: &[u8], bottom: &[u8], mut out: OutBuf<'a>) -> &'a mut [u8] {
    let ones = _mm256_set1_epi8(1);
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 64, 32>((top, bottom), &mut out) {
        // SAFETY: `t` and `b` are 64 bytes (two unaligned 32-byte loads each) and `o` is 32 bytes.
        unsafe {
            let load = |p: &[u8; 64], at: usize| _mm256_loadu_si256(p.as_ptr().add(at).cast());
            let sum = |at: usize| {
                _mm256_add_epi16(
                    _mm256_maddubs_epi16(load(t, at), ones),
                    _mm256_maddubs_epi16(load(b, at), ones),
                )
            };
            _mm256_storeu_si256(o.cast(), quarter(sum(0), sum(32)));
        }
        done += 32;
    }
    // SAFETY: the loop initialised `0..done` of `out`.
    unsafe {
        out.assume_prefix_and_fill_tail(done, |rem| {
            average_scalar(&top[2 * done..], &bottom[2 * done..], 1, rem)
        })
    }
}

/// Sixteen output pixels from 32 source pixels of each row (four-byte pixels): the even and the odd pixels of
/// each 128-bit lane are moved to its two halves, widened and added.
#[target_feature(enable = "avx2")]
fn average_rgba<'a>(top: &[u8], bottom: &[u8], mut out: OutBuf<'a>) -> &'a mut [u8] {
    // Pixel order inside a lane: 0 2 1 3.
    let pick = _mm256_setr_epi8(
        0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7, 12, 13, 14, 15, 0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7,
        12, 13, 14, 15,
    );
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 64, 32>((top, bottom), &mut out) {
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
            _mm256_storeu_si256(o.cast(), quarter(sum(0), sum(32)));
        }
        done += 32;
    }
    // SAFETY: the loop initialised `0..done` of `out`.
    unsafe {
        out.assume_prefix_and_fill_tail(done, |rem| {
            average_scalar(&top[2 * done..], &bottom[2 * done..], 4, rem)
        })
    }
}

/// Four output pixels (12 bytes) per step from 8 source pixels (24 bytes) of each row, as two 128-bit lanes
/// that each read 16 bytes (4 pixels). The two stores of 8 bytes overlap: the second replaces the first's
/// two spare bytes.
#[target_feature(enable = "avx2")]
fn average_rgb<'a>(top: &[u8], bottom: &[u8], mut out: OutBuf<'a>) -> &'a mut [u8] {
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
    let op = out.as_mut_ptr();
    for i in 0..count {
        let (t, b) = (&top[24 * i..][..28], &bottom[24 * i..][..28]);
        // SAFETY: `t` and `b` hold the 28 bytes loaded and `o` points to 14 writable bytes within `out`.
        unsafe {
            let o = op.add(12 * i);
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
            _mm_storel_epi64(o.cast(), _mm256_castsi256_si128(bytes));
            _mm_storel_epi64(o.add(6).cast(), _mm256_extracti128_si256::<1>(bytes));
        }
    }
    let done = 12 * count;
    // SAFETY: the loop initialised `0..done` of `out`.
    unsafe {
        out.assume_prefix_and_fill_tail(done, |rem| {
            average_scalar(&top[2 * done..], &bottom[2 * done..], 3, rem)
        })
    }
}

/// [`super::blend_generic`] on 32 values per step: `mulhi` is `(w * v) >> 16` for weights of at most 2048.
#[target_feature(enable = "avx2")]
fn blend_generic_avx2<'a>(
    top: &[i16],
    bottom: &[i16],
    (b0, b1): (i32, i32),
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let (w0, w1) = (_mm256_set1_epi16(b0 as i16), _mm256_set1_epi16(b1 as i16));
    let two = _mm256_set1_epi16(2);
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 32, 32>((top, bottom), &mut out) {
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
            _mm256_storeu_si256(o.cast(), _mm256_permute4x64_epi64::<0xD8>(bytes));
        }
        done += 32;
    }
    // SAFETY: the loop initialised `0..done` of `out`.
    unsafe {
        out.assume_prefix_and_fill_tail(done, |rem| {
            generic::blend_scalar(&top[done..], &bottom[done..], (b0, b1), rem)
        })
    }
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

/// Two pixels blended, one per 128-bit lane: `(left * w0 + right * w1) >> 4` per channel as 32-bit values.
/// `spread` puts the bytes of a pixel and its right neighbour (the six or eight bytes at its offset) in the
/// order `l0 r0 l1 r1 ...` as 16-bit values, which `madd` multiplies with the packed weights in `pair`.
///
/// # Safety
///
/// 16 bytes must be readable at `line + at[0]` and at `line + at[1]`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn blend_lanes(line: *const u8, at: [usize; 2], pair: __m256i, spread: __m256i) -> __m256i {
    // SAFETY: the caller guarantees the 16 readable bytes at each offset.
    unsafe {
        let low = _mm_loadu_si128(line.add(at[0]).cast());
        let high = _mm_loadu_si128(line.add(at[1]).cast());
        let both = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high);
        _mm256_srai_epi32::<4>(_mm256_madd_epi16(_mm256_shuffle_epi8(both, spread), pair))
    }
}

/// Four pixels blended as 16-bit values (four per pixel, the first two pixels in the low lane).
///
/// # Safety
///
/// 16 bytes must be readable at `line + index * bytes` for each of the four pixels.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn blend_four(
    line: *const u8,
    (index, pair): (&[u32; 4], &[u32; 4]),
    bytes: usize,
    spread: __m256i,
) -> __m256i {
    // SAFETY: `pair` is 16 bytes; the caller guarantees the reads of the pixels.
    unsafe {
        let all = _mm256_castsi128_si256(_mm_loadu_si128(pair.as_ptr().cast()));
        // The weights of pixels 0 and 2 (one per lane), then of 1 and 3.
        let first = _mm256_permutevar8x32_epi32(all, _mm256_setr_epi32(0, 0, 0, 0, 2, 2, 2, 2));
        let second = _mm256_permutevar8x32_epi32(all, _mm256_setr_epi32(1, 1, 1, 1, 3, 3, 3, 3));
        let at = |k: usize| index[k] as usize * bytes;
        let a = blend_lanes(line, [at(0), at(2)], first, spread);
        let b = blend_lanes(line, [at(1), at(3)], second, spread);
        _mm256_packs_epi32(a, b)
    }
}

dispatch!(
    /// Three-channel [`horizontal`].
    horizontal_rgb, horizontal_rgb_avx2, horizontal_rgb_scalar, (line: &[u8], columns: &Columns, out: &mut [i16])
);
dispatch!(
    /// Four-channel [`horizontal`].
    horizontal_rgba, horizontal_rgba_avx2, horizontal_rgba_scalar, (line: &[u8], columns: &Columns, out: &mut [i16])
);

/// [`horizontal_rgb_avx2`] on CPUs without AVX2.
fn horizontal_rgb_scalar(line: &[u8], columns: &Columns, out: &mut [i16]) {
    generic::horizontal_scalar(line, columns, 0, 3, out);
}

/// [`horizontal_rgba_avx2`] on CPUs without AVX2.
fn horizontal_rgba_scalar(line: &[u8], columns: &Columns, out: &mut [i16]) {
    generic::horizontal_scalar(line, columns, 0, 4, out);
}

/// Groups of four pixels whose 16-byte reads stay in `line`.
fn readable_groups(line: &[u8], columns: &Columns, bytes: usize) -> usize {
    columns
        .index
        .partition_point(|i| *i as usize * bytes + 16 <= line.len())
        / 4
}

/// Three channels, four pixels per step: the 16-bit values of each pixel are compacted to six per two
/// pixels, so the two stores of 16 bytes overlap by their spare values (the next group overwrites the rest).
#[target_feature(enable = "avx2")]
fn horizontal_rgb_avx2(line: &[u8], columns: &Columns, out: &mut [i16]) {
    // The second store of a group ends 14 values after its start.
    let writable = out.len().saturating_sub(2) / 12;
    let groups = readable_groups(line, columns, 3).min(writable);
    let spread = _mm256_setr_epi8(
        0, -1, 3, -1, 1, -1, 4, -1, 2, -1, 5, -1, -1, -1, -1, -1, 0, -1, 3, -1, 1, -1, 4, -1, 2,
        -1, 5, -1, -1, -1, -1, -1,
    );
    let compact = _mm256_setr_epi8(
        0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12, 13, -1, -1, -1, -1, 0, 1, 2, 3, 4, 5, 8, 9, 10, 11, 12,
        13, -1, -1, -1, -1,
    );
    let indexes = columns.index.as_chunks::<4>().0;
    let pairs = columns.pair.as_chunks::<4>().0;
    for (g, (index, pair)) in indexes.iter().zip(pairs).take(groups).enumerate() {
        // SAFETY: the pixels of group `g` are below `readable_groups`, so 16 bytes are readable at each; the
        // two stores cover `out[12 * g..][..14]`, within `out` by `writable`.
        unsafe {
            let packed = blend_four(line.as_ptr(), (index, pair), 3, spread);
            let tight = _mm256_shuffle_epi8(packed, compact);
            let at = out.as_mut_ptr().add(12 * g);
            _mm_storeu_si128(at.cast(), _mm256_castsi256_si128(tight));
            _mm_storeu_si128(at.add(6).cast(), _mm256_extracti128_si256::<1>(tight));
        }
    }
    generic::horizontal_scalar(line, columns, 4 * groups, 3, out);
}

/// Four channels, four pixels per step.
#[target_feature(enable = "avx2")]
fn horizontal_rgba_avx2(line: &[u8], columns: &Columns, out: &mut [i16]) {
    let groups = readable_groups(line, columns, 4);
    let spread = _mm256_setr_epi8(
        0, -1, 4, -1, 1, -1, 5, -1, 2, -1, 6, -1, 3, -1, 7, -1, 0, -1, 4, -1, 1, -1, 5, -1, 2, -1,
        6, -1, 3, -1, 7, -1,
    );
    let indexes = columns.index.as_chunks::<4>().0;
    let pairs = columns.pair.as_chunks::<4>().0;
    let outs = out.as_chunks_mut::<16>().0;
    for ((o, index), pair) in outs.iter_mut().zip(indexes).zip(pairs).take(groups) {
        // SAFETY: the pixels of the group are below `readable_groups`, so 16 bytes are readable at each;
        // `o` is 16 values (the 32 bytes stored).
        unsafe {
            let packed = blend_four(line.as_ptr(), (index, pair), 4, spread);
            _mm256_storeu_si256(o.as_mut_ptr().cast(), packed);
        }
    }
    generic::horizontal_scalar(line, columns, 4 * groups, 4, out);
}

dispatch!(
    /// [`super::horizontal_double`].
    horizontal_double, horizontal_double_avx2, horizontal_double_scalar, (line: &[u8], channels: usize, out: &mut [i16])
);

/// [`horizontal_double_avx2`] on CPUs without AVX2.
fn horizontal_double_scalar(line: &[u8], channels: usize, out: &mut [i16]) {
    generic::double_scalar(line, channels, 0..line.len() / channels, out);
}

/// Two source pixels per step, one in each 128-bit lane: the 16 bytes at the pixel before it hold that pixel
/// and its two neighbours, `shuffle` pairs them as `left mid` for the first destination pixel and `mid right`
/// for the second, and `maddubs` weighs the pairs with 32 and 96. The first and the last pixels (and the
/// leftovers) are left to the scalar code.
#[target_feature(enable = "avx2")]
fn horizontal_double_avx2(line: &[u8], channels: usize, out: &mut [i16]) {
    let width = line.len() / channels;
    let (shuffle, weights) = if channels == 3 {
        (
            _mm256_setr_epi8(
                0, 3, 1, 4, 2, 5, 3, 6, 4, 7, 5, 8, -1, -1, -1, -1, 0, 3, 1, 4, 2, 5, 3, 6, 4, 7,
                5, 8, -1, -1, -1, -1,
            ),
            _mm256_setr_epi8(
                32, 96, 32, 96, 32, 96, 96, 32, 96, 32, 96, 32, 0, 0, 0, 0, 32, 96, 32, 96, 32, 96,
                96, 32, 96, 32, 96, 32, 0, 0, 0, 0,
            ),
        )
    } else {
        (
            _mm256_setr_epi8(
                0, 4, 1, 5, 2, 6, 3, 7, 4, 8, 5, 9, 6, 10, 7, 11, 0, 4, 1, 5, 2, 6, 3, 7, 4, 8, 5,
                9, 6, 10, 7, 11,
            ),
            _mm256_setr_epi8(
                32, 96, 32, 96, 32, 96, 32, 96, 96, 32, 96, 32, 96, 32, 96, 32, 32, 96, 32, 96, 32,
                96, 32, 96, 96, 32, 96, 32, 96, 32, 96, 32,
            ),
        )
    };
    // The pixel `p` of a step is the first of its pair: the loads of 16 bytes start at the pixel before it and
    // at itself, and the stores of 8 values (the destination pixels of `p` and then `p + 1`) must fit.
    let stores = ((2 * channels * width).saturating_sub(8) / (2 * channels)).saturating_sub(1);
    let loads = (channels * width).saturating_sub(16) / channels;
    let pairs = stores.min(loads).div_ceil(2);
    generic::double_scalar(line, channels, 0..width.min(1), out);
    for g in 0..pairs {
        let p = 1 + 2 * g;
        // SAFETY: `p <= loads` puts the 16 bytes read from the second pixel of the pair inside `line` (the
        // first read starts earlier), and `p <= stores` puts the two stores of 16 bytes, at `2 * channels * p`
        // and `2 * channels * (p + 1)` values, inside `out`.
        unsafe {
            let low = _mm_loadu_si128(line.as_ptr().add((p - 1) * channels).cast());
            let high = _mm_loadu_si128(line.as_ptr().add(p * channels).cast());
            let both = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high);
            let sums = _mm256_maddubs_epi16(_mm256_shuffle_epi8(both, shuffle), weights);
            let at = out.as_mut_ptr().add(2 * channels * p);
            _mm_storeu_si128(at.cast(), _mm256_castsi256_si128(sums));
            _mm_storeu_si128(
                at.add(2 * channels).cast(),
                _mm256_extracti128_si256::<1>(sums),
            );
        }
    }
    generic::double_scalar(line, channels, 1 + 2 * pairs..width, out);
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

    #[test]
    fn the_scalar_fallbacks_of_the_colour_kernels_match_the_vector_ones() {
        for channels in [3usize, 4] {
            let columns = Columns::new(&taps(61, 50, true), 61);
            let line = crate::testing::noise(61 * channels as u32, 1, 9).into_raw();
            let (mut fast, mut slow) = (vec![0; 50 * channels], vec![0; 50 * channels]);
            if channels == 3 {
                horizontal_rgb(&line, &columns, &mut fast);
                horizontal_rgb_scalar(&line, &columns, &mut slow);
            } else {
                horizontal_rgba(&line, &columns, &mut fast);
                horizontal_rgba_scalar(&line, &columns, &mut slow);
            }
            assert_eq!(fast, slow, "{channels} channels");
            let (mut fast, mut slow) = (vec![0; 122 * channels], vec![1; 122 * channels]);
            horizontal_double(&line, channels, &mut fast);
            horizontal_double_scalar(&line, channels, &mut slow);
            assert_eq!(fast, slow, "{channels} channels doubled");
        }
    }
}
