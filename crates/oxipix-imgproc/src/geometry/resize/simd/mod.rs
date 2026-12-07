//! Vector code of the bilinear resize kernels, behind safe functions.
//!
//! Every function has a scalar definition (in [`super::kleidi`] and [`super`]) that the vector versions must
//! equal byte for byte; the tests check it on many inputs. NEON is baseline on aarch64; on x86_64 the Kleidi
//! kernels are safe loops compiled for AVX2, the generic and half kernels use SSE2 and AVX2 intrinsics, all
//! picked at run time; other targets run the scalar code.

#![deny(unsafe_op_in_unsafe_fn)]

use super::generic::Columns;
use super::plan::Plan;
use std::mem::MaybeUninit;

/// Destination byte slice awaiting initialisation.
pub(crate) type Out<'a> = &'a mut [MaybeUninit<u8>];

#[cfg(target_arch = "aarch64")]
mod neon;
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
    use super::{Columns, Plan};
    use crate::geometry::resize::average_scalar;
    use crate::geometry::resize::generic;
    use crate::geometry::resize::kleidi::{blend_scalar, gather_scalar, upscale_columns_scalar};
    use std::mem::MaybeUninit;

    pub(crate) fn gather_row(row: &[u8], plan: &Plan, out: &mut [u8]) {
        gather_scalar(row, plan, out);
    }
    pub(crate) fn blend_rows(a: &[u8], b: &[u8], w: u16, out: &mut [MaybeUninit<u8>]) {
        blend_scalar(a, b, w, out);
    }
    pub(crate) fn average_rows(
        top: &[u8],
        bottom: &[u8],
        channels: usize,
        out: &mut [MaybeUninit<u8>],
    ) {
        average_scalar(top, bottom, channels, out);
    }
    pub(crate) fn upscale_columns(v: &[u16], factor: usize, out: &mut [MaybeUninit<u8>]) {
        upscale_columns_scalar(v, factor, out);
    }
    pub(crate) fn blend_generic(
        top: &[i16],
        bottom: &[i16],
        weights: (i32, i32),
        out: super::Out<'_>,
    ) {
        generic::blend_scalar(top, bottom, weights, out);
    }
    pub(crate) use super::upscale_row_two_pass as upscale_row;
    pub(crate) fn horizontal(line: &[u8], columns: &Columns, channels: usize, out: &mut [i16]) {
        generic::horizontal_scalar(line, columns, 0, channels, out);
    }
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use fallback as arch;

/// Applies every block of `plan` to the source row `row`, writing `out` (a row of the resized picture).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn gather_row(row: &[u8], plan: &Plan, out: &mut [u8]) {
    assert!(row.len() >= plan.src_len && out.len() >= plan.dst_len);
    arch::gather_row(row, plan, out);
}

/// `out[i] = a[i] + (((b[i] - a[i]) * w + 16384) >> 15)`.
pub(crate) fn blend_rows(a: &[u8], b: &[u8], w: u16, out: &mut [MaybeUninit<u8>]) {
    arch::blend_rows(a, b, w, out);
}

/// Gathers `row` horizontally into `cache` and vertically blends `top` and `cache` with `w` into `out`.
pub(crate) fn gather_and_blend(
    row: &[u8],
    plan: &Plan,
    top: &[u8],
    cache: &mut [u8],
    w: u16,
    out: &mut [MaybeUninit<u8>],
) {
    assert!(
        row.len() >= plan.src_len
            && top.len() >= plan.dst_len
            && cache.len() >= plan.dst_len
            && out.len() >= plan.dst_len
    );
    #[cfg(target_arch = "aarch64")]
    arch::gather_and_blend(row, plan, top, cache, w, out);
    #[cfg(not(target_arch = "aarch64"))]
    {
        arch::gather_row(row, plan, cache);
        arch::blend_rows(top, cache, w, out);
    }
}

/// Gathers `row0` and `row1` horizontally, retains `row1` in `cache1`, and blends both with `w` into `out`.
pub(crate) fn gather_pair_and_blend(
    row0: &[u8],
    row1: &[u8],
    plan: &Plan,
    cache0: &mut [u8],
    cache1: &mut [u8],
    w: u16,
    out: &mut [MaybeUninit<u8>],
) {
    assert!(
        row0.len() >= plan.src_len
            && row1.len() >= plan.src_len
            && cache0.len() >= plan.dst_len
            && cache1.len() >= plan.dst_len
            && out.len() >= plan.dst_len
    );
    #[cfg(target_arch = "aarch64")]
    arch::gather_pair_and_blend((row0, row1), plan, (cache0, cache1), w, out);
    #[cfg(not(target_arch = "aarch64"))]
    {
        arch::gather_row(row0, plan, cache0);
        arch::gather_row(row1, plan, cache1);
        arch::blend_rows(cache0, cache1, w, out);
    }
}

/// One row of a shrink by two: `(t[2x] + t[2x+1] + b[2x] + b[2x+1] + 2) >> 2` per channel.
pub(crate) fn average_rows(
    top: &[u8],
    bottom: &[u8],
    channels: usize,
    out: &mut [MaybeUninit<u8>],
) {
    arch::average_rows(top, bottom, channels, out);
}

/// One row of an exact 2x or 4x enlargement from the row of vertical blends `v` (see
/// [`super::kleidi::exact_upscale_into`]).
pub(crate) fn upscale_columns(v: &[u16], factor: usize, out: &mut [MaybeUninit<u8>]) {
    arch::upscale_columns(v, factor, out);
}

/// One output row of an exact enlargement by `factor` from the source rows `top` and `bottom`: their vertical
/// blend with `weights` (into `scratch`, `top.len()` values, unless the vector code does without) and then
/// [`upscale_columns`].
pub(crate) fn upscale_row(
    top: &[u8],
    bottom: &[u8],
    weights: (u16, u16),
    factor: usize,
    scratch: &mut [u16],
    out: Out<'_>,
) {
    arch::upscale_row(top, bottom, weights, factor, scratch, out);
}

/// [`upscale_row`] in two passes: the row of vertical blends, then its columns.
pub(crate) fn upscale_row_two_pass(
    top: &[u8],
    bottom: &[u8],
    weights: (u16, u16),
    factor: usize,
    scratch: &mut [u16],
    out: Out<'_>,
) {
    super::kleidi::vertical_blend((top, bottom), weights, 0..top.len(), scratch);
    upscale_columns(scratch, factor, out);
}

/// One row of the generic resize: `(((b0 * top) >> 16) + ((b1 * bottom) >> 16) + 2) >> 2` saturated to 8 bits,
/// on the horizontally resampled rows `top` and `bottom` (values already shifted right by 4).
pub(crate) fn blend_generic(top: &[i16], bottom: &[i16], weights: (i32, i32), out: Out<'_>) {
    arch::blend_generic(top, bottom, weights, out);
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

/// [`horizontal`] for a row resampled to twice its width, whose weights are fixed (see
/// [`generic::double_scalar`]): `out` holds `2 * line.len()` values.
///
/// # Panics
///
/// If `channels` is not 3 or 4, or `out` is not twice as long as `line`.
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

/// A vector of `len` bytes that `fill` writes completely, without zeroing the allocation first.
///
/// Every kernel of the resize writes each byte of its output once without reading it, so the zero fill of a
/// new picture is wasted work.
pub(crate) fn filled(len: usize, fill: impl FnOnce(&mut [MaybeUninit<u8>])) -> Vec<u8> {
    let mut data = Vec::<u8>::with_capacity(len);
    fill(&mut data.spare_capacity_mut()[..len]);
    // SAFETY: `fill` writes every byte of the slice before returning; a panic unwinds past this line and
    // drops the empty vector.
    unsafe { data.set_len(len) };
    data
}

/// Exposes an already-initialised byte buffer as `&mut [MaybeUninit<u8>]` for kernels that write every byte.
pub(crate) fn write_into(out: &mut [u8], fill: impl FnOnce(&mut [MaybeUninit<u8>])) {
    // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, `out` is already initialised, and all
    // resize kernels only write initialised bytes into the output slice.
    let buf = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), out.len())
    };
    fill(buf);
}

/// The blocks of two source rows and the output row they make, `I` source values and `O` output values at
/// a time (the leftover values are not visited).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
pub(super) fn blocks<'a, T, const I: usize, const O: usize>(
    (top, bottom): (&'a [T], &'a [T]),
    out: &'a mut [MaybeUninit<u8>],
) -> impl Iterator<Item = (&'a mut [MaybeUninit<u8>; O], &'a [T; I], &'a [T; I])> {
    out.as_chunks_mut::<O>()
        .0
        .iter_mut()
        .zip(top.as_chunks::<I>().0)
        .zip(bottom.as_chunks::<I>().0)
        .map(|((o, t), b)| (o, t, b))
}
