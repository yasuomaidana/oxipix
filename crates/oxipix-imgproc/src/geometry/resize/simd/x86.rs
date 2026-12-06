//! x86_64 versions of the row kernels: the scalar loops, compiled with AVX2 enabled and chosen at run time.
//!
//! The loops are plain safe code written so that LLVM vectorises them; the `target_feature` wrappers only
//! let it use 256-bit registers (and instructions such as `pmulhw`, `pmulhrsw` and `packuswb` at that width).

use crate::geometry::resize::average_scalar;
use crate::geometry::resize::generic;
use crate::geometry::resize::kleidi::{blend_scalar, gather_scalar, upscale_columns_scalar};
use crate::geometry::resize::plan::Plan;

/// Whether the CPU runs AVX2.
fn avx2() -> bool {
    is_x86_feature_detected!("avx2")
}

/// Defines a safe function that runs `$scalar` compiled for AVX2 when the CPU has it.
macro_rules! with_avx2 {
    ($(#[$doc:meta])* $name:ident, $inner:ident, $scalar:path, ($($arg:ident: $ty:ty),*)) => {
        #[target_feature(enable = "avx2")]
        fn $inner($($arg: $ty),*) {
            $scalar($($arg),*)
        }

        $(#[$doc])*
        pub(crate) fn $name($($arg: $ty),*) {
            // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2.
            let run: fn($($ty),*) = if avx2() { |$($arg),*| unsafe { $inner($($arg),*) } } else { $scalar };
            run($($arg),*)
        }
    };
}

with_avx2!(
    /// AVX2 [`super::blend_rows`].
    blend_rows, blend_rows_avx2, blend_scalar, (a: &[u8], b: &[u8], w: u16, out: &mut [u8])
);
with_avx2!(
    /// AVX2 [`super::average_rows`].
    average_rows, average_rows_avx2, average_scalar, (top: &[u8], bottom: &[u8], channels: usize, out: &mut [u8])
);
with_avx2!(
    /// AVX2 [`super::blend_generic`].
    blend_generic, blend_generic_avx2, generic::blend_scalar, (top: &[i16], bottom: &[i16], weights: (i32, i32), out: &mut [u8])
);
with_avx2!(
    /// AVX2 [`super::upscale_columns`].
    upscale_columns, upscale_columns_avx2, upscale_columns_scalar, (v: &[u16], factor: usize, out: &mut [u8])
);
with_avx2!(
    /// AVX2 [`super::gather_row`].
    gather_row, gather_row_avx2, gather_scalar, (row: &[u8], plan: &Plan, out: &mut [u8])
);
