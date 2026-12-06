//! Vector code of the bilinear resize kernels, behind safe functions.
//!
//! Every function has a scalar definition (in [`super::kleidi`] and [`super`]) that the vector versions must
//! equal byte for byte; the tests check it on many inputs. NEON is baseline on aarch64; on x86_64 the same safe
//! loops are compiled for AVX2 and picked at run time; other targets run the scalar code.

#![deny(unsafe_op_in_unsafe_fn)]

use super::plan::Plan;

#[cfg(target_arch = "aarch64")]
mod neon;
#[cfg(target_arch = "aarch64")]
use neon as arch;

#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
use x86 as arch;

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod fallback {
    use super::Plan;
    use crate::geometry::resize::average_scalar;
    use crate::geometry::resize::generic;
    use crate::geometry::resize::kleidi::{blend_scalar, gather_scalar, upscale_columns_scalar};

    pub(crate) fn gather_row(row: &[u8], plan: &Plan, out: &mut [u8]) {
        gather_scalar(row, plan, out);
    }
    pub(crate) fn blend_rows(a: &[u8], b: &[u8], w: u16, out: &mut [u8]) {
        blend_scalar(a, b, w, out);
    }
    pub(crate) fn average_rows(top: &[u8], bottom: &[u8], channels: usize, out: &mut [u8]) {
        average_scalar(top, bottom, channels, out);
    }
    pub(crate) fn upscale_columns(v: &[u16], factor: usize, out: &mut [u8]) {
        upscale_columns_scalar(v, factor, out);
    }
    pub(crate) fn blend_generic(top: &[i16], bottom: &[i16], weights: (i32, i32), out: &mut [u8]) {
        generic::blend_scalar(top, bottom, weights, out);
    }
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use fallback as arch;

/// Applies every block of `plan` to the source row `row`, writing `out` (a row of the resized picture).
pub(crate) fn gather_row(row: &[u8], plan: &Plan, out: &mut [u8]) {
    arch::gather_row(row, plan, out);
}

/// `out[i] = a[i] + (((b[i] - a[i]) * w + 16384) >> 15)`.
pub(crate) fn blend_rows(a: &[u8], b: &[u8], w: u16, out: &mut [u8]) {
    arch::blend_rows(a, b, w, out);
}

/// One row of a shrink by two: `(t[2x] + t[2x+1] + b[2x] + b[2x+1] + 2) >> 2` per channel.
pub(crate) fn average_rows(top: &[u8], bottom: &[u8], channels: usize, out: &mut [u8]) {
    arch::average_rows(top, bottom, channels, out);
}

/// One row of an exact 2x or 4x enlargement from the row of vertical blends `v` (see
/// [`super::kleidi::exact_upscale_into`]).
pub(crate) fn upscale_columns(v: &[u16], factor: usize, out: &mut [u8]) {
    arch::upscale_columns(v, factor, out);
}

/// One row of the generic resize: `(((b0 * top) >> 16) + ((b1 * bottom) >> 16) + 2) >> 2` saturated to 8 bits,
/// on the horizontally resampled rows `top` and `bottom` (values already shifted right by 4).
pub(crate) fn blend_generic(top: &[i16], bottom: &[i16], weights: (i32, i32), out: &mut [u8]) {
    arch::blend_generic(top, bottom, weights, out);
}
