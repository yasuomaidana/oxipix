//! The row loops of [`super::boxed`]. On x86_64 they are compiled for AVX2 too and chosen at run time: the same safe
//! loops, which the compiler turns into vectors.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(target_arch = "x86_64"))]
pub(super) use super::boxed::{double, round, slide};
#[cfg(target_arch = "x86_64")]
pub(super) use x86::{double, round, slide};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::boxed::{self, Mean};

    /// The function `$name` of [`boxed`], compiled for AVX2 where the CPU has it.
    macro_rules! with_avx2 {
        ($name:ident [$($bounds:tt)*] $($arg:ident: $type:ty),*) => {
            pub(in super::super) fn $name<$($bounds)*>($($arg: $type),*) {
                #[target_feature(enable = "avx2")]
                fn vector<$($bounds)*>($($arg: $type),*) {
                    boxed::$name($($arg),*);
                }
                // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2.
                let vector: fn($($type),*) = |$($arg),*| unsafe { vector($($arg),*) };
                let avx2 = is_x86_feature_detected!("avx2");
                let run = if avx2 { vector } else { boxed::$name };
                run($($arg),*);
            }
        };
    }

    with_avx2!(double [T: Copy + Into<u16>] half: &[T], reach: usize, last: Option<&[u8]>, out: &mut [u16]);
    with_avx2!(round [] sums: &[u16], mean: &Mean, out: &mut [u8]);
    with_avx2!(slide [] sums: &mut [u16], enters: &[u8], leaves: &[u8], mean: &Mean, out: &mut [u8]);
}
