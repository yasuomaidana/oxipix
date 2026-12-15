//! The vector loops of ORB compiled for the instructions the processor has. On x86_64 the wider registers only
//! change the speed: Rust does not fuse a multiply and an add on its own, and the smoothing is told whether to.

use super::smooth::{Buffers, patch_with};
use super::turn::{Offsets, Pattern, turn_into};
use image::GrayImage;
use std::ops::Range;

type Ranges = (Range<usize>, Range<usize>);

fn portable(fused: bool, image: &GrayImage, (xs, ys): Ranges, buffers: &mut Buffers) {
    if fused {
        patch_with::<true>(image, xs, ys, buffers);
    } else {
        patch_with::<false>(image, xs, ys, buffers);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn avx2(fused: bool, image: &GrayImage, ranges: Ranges, buffers: &mut Buffers) {
    let (xs, ys) = ranges;
    if fused {
        patch_with::<true>(image, xs, ys, buffers);
    } else {
        patch_with::<false>(image, xs, ys, buffers);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn turn_avx2(pattern: &Pattern, angle: f32, out: &mut Offsets) {
    turn_into(pattern, angle, out);
}

/// Whether the AVX2 versions may run.
#[cfg(target_arch = "x86_64")]
fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
}

/// [`turn_into`].
pub(super) fn turn(pattern: &Pattern, angle: f32, out: &mut Offsets) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the processor has the features the function is compiled for.
        return unsafe { turn_avx2(pattern, angle, out) };
    }
    turn_into(pattern, angle, out);
}

/// `patch_with` for the columns `xs` and rows `ys`.
pub(super) fn run(
    fused: bool,
    image: &GrayImage,
    xs: Range<usize>,
    ys: Range<usize>,
    buffers: &mut Buffers,
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2() {
        // SAFETY: the processor has the features the function is compiled for.
        return unsafe { avx2(fused, image, (xs, ys), buffers) };
    }
    portable(fused, image, (xs, ys), buffers);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use rstest::rstest;

    /// Wider registers must not change a pixel.
    #[rstest]
    #[case(true)]
    #[case(false)]
    fn the_dispatched_code_equals_the_portable_code(#[case] fused: bool) {
        let image = noise(50, 40, 11);
        let (mut a, mut b) = (Buffers::default(), Buffers::default());
        portable(fused, &image, (3..50, 0..17), &mut a);
        run(fused, &image, 3..50, 0..17, &mut b);
        assert_eq!(a.blurred(), b.blurred());
    }
}
