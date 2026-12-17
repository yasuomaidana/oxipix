//! Vector code of the bilinear resize kernels, behind safe functions.
//!
//! Every function has a scalar definition (in [`super::kleidi`] and [`super`]) that the vector versions must
//! equal byte for byte; the tests check it on many inputs. NEON is baseline on aarch64; on x86_64 the Kleidi
//! kernels are safe loops compiled for AVX2, the generic and half kernels use SSE2 and AVX2 intrinsics, all
//! picked at run time; other targets run the scalar code.

#![deny(unsafe_op_in_unsafe_fn)]

use super::exact;
use super::generic::Columns;
use super::plan::Plan;

pub(crate) use crate::bands::{OutBuf, filled};

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
mod neon_exact;
#[cfg(target_arch = "aarch64")]
mod neon_gather;
#[cfg(target_arch = "aarch64")]
use neon as arch;

#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
use x86 as arch;

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod fallback {
    use super::{Columns, OutBuf, Plan};
    use crate::geometry::resize::average_scalar;
    use crate::geometry::resize::generic;
    use crate::geometry::resize::kleidi::{blend_scalar, gather_scalar, upscale_columns_scalar};

    pub(crate) fn gather_row(row: &[u8], plan: &Plan, out: &mut [u8]) {
        gather_scalar(row, plan, out);
    }
    pub(crate) fn blend_rows<'a>(a: &[u8], b: &[u8], w: u16, out: OutBuf<'a>) -> &'a mut [u8] {
        blend_scalar(a, b, w, out)
    }
    pub(crate) fn average_rows<'a>(
        top: &[u8],
        bottom: &[u8],
        channels: usize,
        out: OutBuf<'a>,
    ) -> &'a mut [u8] {
        average_scalar(top, bottom, channels, out)
    }
    pub(crate) fn upscale_columns<'a>(v: &[u16], factor: usize, out: OutBuf<'a>) -> &'a mut [u8] {
        upscale_columns_scalar(v, factor, out)
    }
    pub(crate) use super::upscale_row_two_pass as upscale_row;
    pub(crate) use crate::geometry::resize::generic::blend_scalar as blend_generic;
    pub(crate) fn horizontal(line: &[u8], columns: &Columns, channels: usize, out: &mut [i16]) {
        generic::horizontal_scalar(line, columns, 0, channels, out);
    }
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use fallback as arch;

/// Copies `src` into `out` and returns the initialised slice.
pub(crate) fn copy_from_slice<'a>(mut out: OutBuf<'a>, src: &[u8]) -> &'a mut [u8] {
    assert_eq!(out.len(), src.len());
    // SAFETY: `out.len() == src.len()`, borrows do not overlap, and all `src.len()` bytes are written.
    unsafe {
        std::ptr::copy_nonoverlapping(src.as_ptr(), out.as_mut_ptr(), src.len());
        out.assume_init()
    }
}

/// Applies every block of `plan` to the source row `row`, writing `out` (a row of the resized picture).
pub(crate) fn gather_row(row: &[u8], plan: &Plan, out: &mut [u8]) {
    assert!(row.len() >= plan.src_len && out.len() >= plan.dst_len);
    arch::gather_row(row, plan, out);
}

/// `out[i] = a[i] + (((b[i] - a[i]) * w + 16384) >> 15)`.
pub(crate) fn blend_rows<'a>(a: &[u8], b: &[u8], w: u16, out: OutBuf<'a>) -> &'a mut [u8] {
    arch::blend_rows(a, b, w, out)
}

/// Gathers `row` horizontally into `cache` and vertically blends `top` and `cache` with `w` into `out`.
pub(crate) fn gather_and_blend<'a>(
    row: &[u8],
    plan: &Plan,
    top: &[u8],
    cache: &mut [u8],
    w: u16,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    assert!(
        row.len() >= plan.src_len
            && top.len() >= plan.dst_len
            && cache.len() >= plan.dst_len
            && out.len() == plan.dst_len
    );
    #[cfg(target_arch = "aarch64")]
    return arch::gather_and_blend(row, plan, top, cache, w, out);
    #[cfg(not(target_arch = "aarch64"))]
    {
        arch::gather_row(row, plan, cache);
        arch::blend_rows(top, cache, w, out)
    }
}

/// Gathers `row0` and `row1` horizontally, retains `row1` in `cache1`, and blends both with `w` into `out`.
pub(crate) fn gather_pair_and_blend<'a>(
    row0: &[u8],
    row1: &[u8],
    plan: &Plan,
    cache0: &mut [u8],
    cache1: &mut [u8],
    w: u16,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    assert!(
        row0.len() >= plan.src_len
            && row1.len() >= plan.src_len
            && cache0.len() >= plan.dst_len
            && cache1.len() >= plan.dst_len
            && out.len() == plan.dst_len
    );
    #[cfg(target_arch = "aarch64")]
    return arch::gather_pair_and_blend((row0, row1), plan, (cache0, cache1), w, out);
    #[cfg(not(target_arch = "aarch64"))]
    {
        arch::gather_row(row0, plan, cache0);
        arch::gather_row(row1, plan, cache1);
        arch::blend_rows(cache0, cache1, w, out)
    }
}

/// Two output rows of `rows = [top0, bottom0, top1, bottom1]` with the weights `w`, into `out` (the two rows),
/// as [`gather_pair_and_blend`] twice (the caches then hold what the second left in them: its bottom row in
/// `cache1`).
#[cfg_attr(target_arch = "aarch64", allow(unused_variables))]
pub(crate) fn gather_quad_and_blend<'a>(
    rows: [&[u8]; 4],
    plan: &Plan,
    (cache0, cache1): (&mut [u8], &mut [u8]),
    w: (u16, u16),
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    assert!(
        rows.iter().all(|r| r.len() >= plan.src_len)
            && cache1.len() >= plan.dst_len
            && out.len() == 2 * plan.dst_len
    );
    #[cfg(target_arch = "aarch64")]
    return arch::gather_quad_and_blend(rows, plan, cache1, w, out);
    #[cfg(not(target_arch = "aarch64"))]
    out.write_two(plan.dst_len, |first, second| {
        let a = gather_pair_and_blend(rows[0], rows[1], plan, cache0, cache1, w.0, first);
        let b = gather_pair_and_blend(rows[2], rows[3], plan, cache0, cache1, w.1, second);
        (a, b)
    })
}

#[cfg_attr(not(test), allow(dead_code))]
/// One row of a shrink by two: `(t[2x] + t[2x+1] + b[2x] + b[2x+1] + 2) >> 2` per channel.
pub(crate) fn average_rows<'a>(
    top: &[u8],
    bottom: &[u8],
    channels: usize,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    arch::average_rows(top, bottom, channels, out)
}

/// [`average_band`] one row pair at a time, for the targets without a faster one.
#[cfg(not(target_arch = "aarch64"))]
pub(crate) fn average_band_rows<'a>(
    src: &[u8],
    stride: usize,
    channels: usize,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    let row_len = stride / 2;
    out.write_rows(row_len, |y, row| {
        let pair = &src[2 * y * stride..][..2 * stride];
        arch::average_rows(&pair[..stride], &pair[stride..], channels, row)
    })
}

/// The rows of `out` (each half the `stride` bytes of a source row) shrunk by two from the `2 * rows` source rows
/// of `src`: [`average_rows`] on each pair, without the checks of a row at a time.
pub(crate) fn average_band<'a>(
    src: &[u8],
    stride: usize,
    channels: usize,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    #[cfg(target_arch = "aarch64")]
    return arch::average_band(src, stride, channels, out);
    #[cfg(not(target_arch = "aarch64"))]
    average_band_rows(src, stride, channels, out)
}

/// One row of an exact 2x or 4x enlargement from the row of vertical blends `v` (see
/// [`super::kleidi::exact_upscale_into`]).
pub(crate) fn upscale_columns<'a>(v: &[u16], factor: usize, out: OutBuf<'a>) -> &'a mut [u8] {
    arch::upscale_columns(v, factor, out)
}

/// One output row of an exact enlargement by `factor` from the source rows `top` and `bottom`: their vertical
/// blend with `weights` (into `scratch`, `top.len()` values, unless the vector code does without) and then
/// [`upscale_columns`].
pub(crate) fn upscale_row<'a>(
    top: &[u8],
    bottom: &[u8],
    weights: (u16, u16),
    factor: usize,
    scratch: &mut [u16],
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    arch::upscale_row(top, bottom, weights, factor, scratch, out)
}

/// [`upscale_row`] in two passes: the row of vertical blends, then its columns.
pub(crate) fn upscale_row_two_pass<'a>(
    top: &[u8],
    bottom: &[u8],
    weights: (u16, u16),
    factor: usize,
    scratch: &mut [u16],
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    super::kleidi::vertical_blend((top, bottom), weights, 0..top.len(), scratch);
    upscale_columns(scratch, factor, out)
}

/// One row of the generic resize: `(((b0 * top) >> 16) + ((b1 * bottom) >> 16) + 2) >> 2` saturated to 8 bits,
/// on the horizontally resampled rows `top` and `bottom` (values already shifted right by 4).
pub(crate) fn blend_generic<'a>(
    top: &[i16],
    bottom: &[i16],
    weights: (i32, i32),
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    arch::blend_generic(top, bottom, weights, out)
}

/// One source row of the generic resize resampled to the destination columns: `(left * w0 + right * w1) >> 4`
/// per channel into `out` (`columns.index.len() * channels` values).
///
/// # Panics
///
/// If `line` is too short for the columns or `out` too short for the destination row.
pub(crate) fn horizontal(line: &[u8], columns: &Columns, channels: usize, out: &mut [i16]) {
    // The vector code reads and writes without further checks within these extents.
    assert!(
        line.len() >= columns.reach() * channels && out.len() >= columns.index.len() * channels,
        "the row does not fit the columns"
    );
    arch::horizontal(
        line,
        columns,
        channels,
        &mut out[..columns.index.len() * channels],
    );
}

/// One source row resampled to the destination columns: [`horizontal_double`] for a `doubling` of three or four
/// channels where the target has a vector kernel for it (x86-64), [`horizontal`] otherwise.
pub(crate) fn resample(
    line: &[u8],
    columns: &Columns,
    (channels, doubling): (usize, bool),
    out: &mut [i16],
) {
    #[cfg(target_arch = "x86_64")]
    if doubling {
        return horizontal_double(line, channels, out);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = doubling;
    horizontal(line, columns, channels, out);
}

/// [`horizontal`] for a row resampled to twice its width, whose weights are fixed (see
/// [`generic::double_scalar`]): `out` holds `2 * line.len()` values.
///
/// # Panics
///
/// If `channels` is not 3 or 4, or `out` is not twice as long as `line`.
#[cfg_attr(not(any(test, target_arch = "x86_64")), allow(dead_code))]
pub(crate) fn horizontal_double(line: &[u8], channels: usize, out: &mut [i16]) {
    assert!(
        matches!(channels, 3 | 4) && out.len() == 2 * line.len() && !line.is_empty(),
        "doubling is for three or four channels and a destination row twice the source row"
    );
    #[cfg(target_arch = "x86_64")]
    arch::horizontal_double(line, channels, out);
    #[cfg(not(target_arch = "x86_64"))]
    super::generic::double_scalar(line, channels, 0..line.len() / channels, out);
}

/// `out[i] = top[i] * (256 - weight) + bottom[i] * weight` (the vertical blend of an exact resize, see
/// [`exact::vertical_scalar`]).
pub(crate) fn exact_vertical(top: &[u8], bottom: &[u8], weight: u16, out: &mut [u16]) {
    assert!(weight <= 256 && top.len() == out.len() && bottom.len() == out.len());
    #[cfg(target_arch = "aarch64")]
    neon_exact::vertical(top, bottom, weight, out);
    #[cfg(not(target_arch = "aarch64"))]
    exact::vertical_scalar(top, bottom, weight, out);
}

/// One row of an exact resize from the vertically blended source row `v` (see [`exact::horizontal_scalar`]).
///
/// # Panics
///
/// If `v` is too short for the columns or `out` is not as long as them.
pub(crate) fn exact_horizontal<'a>(
    v: &[u16],
    columns: &exact::Columns,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    // The vector code reads without further checks within these extents.
    assert!(
        v.len() >= columns.reach() && out.len() == columns.len(),
        "the row does not fit the columns"
    );
    #[cfg(target_arch = "aarch64")]
    return neon_exact::horizontal(v, columns, out);
    #[cfg(not(target_arch = "aarch64"))]
    exact::horizontal_scalar(v, columns, 0, out)
}

/// Runs `fill` over `out` and verifies every byte was written.
pub(crate) fn write_into(out: &mut [u8], fill: impl FnOnce(OutBuf<'_>) -> &mut [u8]) {
    let ptr = out.as_mut_ptr();
    let len = out.len();
    // SAFETY: `MaybeUninit<u8>` matches `u8`, `out` is exclusively borrowed, and `assert_eq!` checks the result.
    let done = fill(unsafe { OutBuf::from_raw_parts_mut(ptr, len) });
    assert_eq!(done.len(), len);
    assert_eq!(done.as_ptr(), ptr);
}

/// Yields `(out_ptr, top_chunk, bottom_chunk)` for each full step of `I` source values and `O` output bytes.
#[cfg(target_arch = "x86_64")]
pub(super) fn blocks<'a, T, const I: usize, const O: usize>(
    (top, bottom): (&'a [T], &'a [T]),
    out: &mut OutBuf<'_>,
) -> impl Iterator<Item = (*mut u8, &'a [T; I], &'a [T; I])> {
    let base = out.as_mut_ptr();
    let count = (out.len() / O).min(top.len() / I).min(bottom.len() / I);
    top.as_chunks::<I>()
        .0
        .iter()
        .zip(bottom.as_chunks::<I>().0)
        .take(count)
        .enumerate()
        .map(move |(i, (t, b))| (base.wrapping_add(i * O), t, b))
}
