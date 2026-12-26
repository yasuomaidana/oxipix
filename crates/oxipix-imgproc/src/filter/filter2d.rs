//! `filter2D`: correlation of an 8-bit image with a square `f32` kernel.
//!
//! The sum is organised by kernel tap: for each tap, one weighted copy of a shifted row is added to a row of
//! `f32` accumulators, so the inner loop is a plain element-wise multiply-add that vectorises. Pixels outside
//! the picture repeat the nearest edge pixel; results are rounded and saturated to 0..=255.

mod fixed;

pub use fixed::IntegerKernel;

use crate::rows::{clamp_row, for_each_band, pad_row};
use image::{ImageBuffer, Pixel};

/// Correlates every channel with the `side x side` row-major `kernel` (`side` odd).
///
/// # Panics
///
/// Panics when `side` is even or zero, or when `kernel` does not hold `side * side` values.
#[must_use]
pub fn filter2d<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    kernel: &[f32],
    side: usize,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    assert!(
        side % 2 == 1 && kernel.len() == side * side,
        "the kernel must be square with an odd side"
    );
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return image.clone();
    }
    if let Some(plan) = IntegerKernel::new(kernel, side) {
        let c = usize::from(P::CHANNEL_COUNT);
        let raw = plan.apply(image.as_raw(), w as usize * c, c);
        return ImageBuffer::from_raw(w, h, raw).expect("same length as the input buffer");
    }
    general(image, kernel, side)
}

/// The `f32` correlation, in tap order, for every kernel.
fn general<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    kernel: &[f32],
    side: usize,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (w, h) = image.dimensions();
    let c = usize::from(P::CHANNEL_COUNT);
    let (r, row_len, height) = (side / 2, w as usize * c, h as usize);
    let stride = row_len + 2 * r * c;
    let mut padded = Vec::with_capacity(stride * height);
    let mut row = Vec::new();
    for src in image.as_raw().chunks_exact(row_len) {
        pad_row(src, c, r, &mut row);
        padded.extend_from_slice(&row);
    }
    let mut out = vec![0u8; row_len * height];
    for_each_band(&mut out, row_len, |first, band| {
        let mut acc = vec![0.0f32; row_len];
        for (k, dst) in band.chunks_exact_mut(row_len).enumerate() {
            acc.fill(0.0);
            for (j, weight) in kernel.iter().enumerate() {
                let source = clamp_row(first + k, (j / side) as isize - r as isize, height);
                let line = &padded[source * stride + (j % side) * c..];
                acc.iter_mut()
                    .zip(line)
                    .for_each(|(a, s)| *a += weight * f32::from(*s));
            }
            dst.iter_mut()
                .zip(&acc)
                .for_each(|(d, a)| *d = a.round().clamp(0.0, 255.0) as u8);
        }
    });
    ImageBuffer::from_raw(w, h, out).expect("same length as the input buffer")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blur::box_blur;
    use crate::testing::noise;
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use rstest::rstest;

    #[test]
    fn the_identity_kernel_keeps_the_picture() {
        let image = noise(13, 9, 3);
        let identity = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(filter2d(&image, &identity, 3), image);
    }

    #[rstest]
    #[case(3)]
    #[case(5)]
    fn a_box_kernel_is_a_box_blur(#[case] side: usize) {
        let image = noise(31, 17, 8);
        let kernel = vec![1.0 / (side * side) as f32; side * side];
        let got = filter2d(&image, &kernel, side);
        let want = box_blur(&image, (side / 2) as u32);
        assert!(
            got.iter()
                .zip(want.iter())
                .all(|(a, b)| a.abs_diff(*b) <= 1)
        );
    }

    fn colour(w: u32, h: u32, seed: u32) -> RgbImage {
        let grey = noise(w * 3, h, seed);
        RgbImage::from_fn(w, h, |x, y| {
            Rgb(std::array::from_fn(|c| {
                grey.get_pixel(x * 3 + c as u32, y).0[0]
            }))
        })
    }

    /// Both paths on `image`; the fast one must be taken for `kernel` when `expect_fast`.
    fn same_bytes<P: Pixel<Subpixel = u8>>(
        image: &ImageBuffer<P, Vec<u8>>,
        kernel: &[f32],
        side: usize,
        expect_fast: bool,
    ) {
        assert_eq!(IntegerKernel::new(kernel, side).is_some(), expect_fast);
        assert_eq!(
            filter2d(image, kernel, side).as_raw(),
            general(image, kernel, side).as_raw()
        );
    }

    #[rstest]
    #[case(3)]
    #[case(5)]
    #[case(7)]
    fn box_kernels_take_the_integer_path_with_the_same_bytes(#[case] side: usize) {
        let kernel = vec![1.0 / (side * side) as f32; side * side];
        for (w, h) in [(1, 1), (2, 3), (13, 9), (40, 70), (451, 33)] {
            same_bytes(&noise(w, h, 3), &kernel, side, true);
            same_bytes(&colour(w, h, 1), &kernel, side, true);
        }
    }

    #[test]
    fn bands_of_a_large_picture_join_without_a_seam() {
        // 300 000 bytes: above the size from which the bands run on several threads.
        same_bytes(&colour(500, 200, 4), &[1.0 / 25.0; 25], 5, true);
        let row = [1.0f32, 2.0, 1.0];
        let kernel: Vec<f32> = (0..9).map(|j| row[j / 3] * row[j % 3] / 17.0).collect();
        same_bytes(&colour(500, 200, 5), &kernel, 3, true);
    }

    #[test]
    fn binomial_and_other_integer_patterns_keep_the_bytes() {
        let row = [1.0f32, 4.0, 6.0, 4.0, 1.0];
        let binomial: Vec<f32> = (0..25).map(|j| row[j / 5] * row[j % 5] / 257.0).collect();
        same_bytes(&noise(37, 41, 5), &binomial, 5, true);
        // Not of rank one, so the window is summed directly.
        let mut plus = vec![0.0f32; 25];
        for j in [2, 7, 10, 11, 12, 13, 14, 17, 22] {
            plus[j] = 1.0 / 9.0;
        }
        same_bytes(&noise(37, 41, 6), &plus, 5, true);
        same_bytes(&noise(37, 41, 7), &[1.0 / 9.0; 9], 3, true);
    }

    #[test]
    fn the_integer_form_reports_its_pattern_and_conversion() {
        let kernel = IntegerKernel::new(&[1.0 / 9.0; 9], 3).expect("a box kernel");
        assert_eq!((kernel.side(), kernel.weights()), (3, &[1i16; 9][..]));
        // The byte of the largest sum, 9 * 255, is 255 and of a sum of 9 is 1.
        let convert =
            |sum: u32| (sum * kernel.multiplier() + (1 << (kernel.shift() - 1))) >> kernel.shift();
        assert_eq!((convert(9 * 255), convert(9)), (255, 1));
        // Sums that would overflow 16 bits have no integer form.
        let mut heavy = vec![100.0f32; 9];
        heavy[0] = 1.0;
        assert!(IntegerKernel::new(&heavy, 3).is_none());
        // Sides outside 3 to 7 and weights that are not numbers.
        assert!(IntegerKernel::new(&[1.0 / 81.0; 81], 9).is_none());
        assert!(IntegerKernel::new(&[f32::NAN; 9], 3).is_none());
        // Weights too small for a 32-bit fixed-point multiplier.
        assert!(IntegerKernel::new(&[1e-12; 9], 3).is_none());
    }

    #[test]
    fn kernels_without_a_proof_take_the_general_path() {
        let image = noise(9, 9, 2);
        // A half-way tie (0.5 of an odd sum), one with a negative weight and an irrational pattern.
        same_bytes(
            &image,
            &[0.0, -0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            3,
            false,
        );
        same_bytes(
            &image,
            &[0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0],
            3,
            false,
        );
        same_bytes(
            &image,
            &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
            3,
            false,
        );
        same_bytes(&image, &[0.0; 9], 3, false);
    }

    #[test]
    fn accepted_random_patterns_never_change_a_byte() {
        let mut seed = 0x2545_f491u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let image = noise(53, 35, 9);
        for round in 0..300 {
            let side = [3, 5, 7][round % 3];
            let pattern: Vec<u32> = (0..side * side)
                .map(|_| if next() % 3 == 0 { next() % 4 } else { 0 })
                .collect();
            let total: u32 = pattern.iter().sum::<u32>().max(1);
            let scale = (1 + next() % 40) as f32 / (total as f32 * (1 + next() % 3) as f32);
            let kernel: Vec<f32> = pattern.iter().map(|m| *m as f32 * scale).collect();
            // Whatever the plan decides, the bytes equal the reference.
            assert_eq!(
                filter2d(&image, &kernel, side).as_raw(),
                general(&image, &kernel, side).as_raw(),
                "{kernel:?}"
            );
        }
    }

    const SHARPEN: [f32; 9] = [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0];
    const LAPLACIAN: [f32; 9] = [-1.0, -1.0, -1.0, -1.0, 8.0, -1.0, -1.0, -1.0, -1.0];
    /// Of rank one with negative weights, so the separable passes carry two's complement sums.
    const SOBEL: [f32; 9] = [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0];

    /// Random black and white pixels: sums reach both ends of their range.
    fn extremes(w: u32, h: u32) -> GrayImage {
        let grey = noise(w, h, 11);
        GrayImage::from_fn(w, h, |x, y| {
            Luma([if grey.get_pixel(x, y).0[0] < 128 {
                0
            } else {
                255
            }])
        })
    }

    #[rstest]
    #[case::sharpen(&SHARPEN, 1.0)]
    #[case::laplacian(&LAPLACIAN, 1.0)]
    #[case::sobel(&SOBEL, 1.0)]
    #[case::sharpen_thirds(&SHARPEN, 1.0 / 3.0)]
    #[case::sobel_quarters_of_three(&SOBEL, 3.0)]
    #[case::all_negative(&[-1.0; 9], 1.0)]
    fn signed_kernels_take_the_integer_path_with_the_same_bytes(
        #[case] weights: &[f32],
        #[case] scale: f32,
    ) {
        let kernel: Vec<f32> = weights.iter().map(|w| w * scale).collect();
        for (w, h) in [(1, 1), (2, 3), (13, 9), (40, 70), (451, 33)] {
            same_bytes(&noise(w, h, 3), &kernel, 3, true);
            same_bytes(&colour(w, h, 1), &kernel, 3, true);
            same_bytes(&extremes(w, h), &kernel, 3, true);
        }
    }

    #[test]
    fn signed_sums_saturate_at_black_and_white() {
        let image = GrayImage::from_fn(5, 5, |x, y| Luma([if (x, y) == (2, 2) { 255 } else { 0 }]));
        let got = filter2d(&image, &SHARPEN, 3);
        // 5 * 255 at the dot and -255 beside it.
        assert_eq!((got.get_pixel(2, 2).0, got.get_pixel(1, 2).0), ([255], [0]));
    }

    #[test]
    fn large_signed_kernels_join_bands_and_refuse_sums_beyond_i16() {
        same_bytes(&colour(500, 200, 6), &SHARPEN, 3, true);
        let mut wide = [1.0f32; 49];
        wide[24] = -1.0;
        same_bytes(&colour(31, 29, 2), &wide, 7, true);
        // 129 * 255 does not fit 16 signed bits, on either side of zero.
        let mut heavy = [0.0f32; 9];
        heavy[..3].copy_from_slice(&[-1.0, 64.0, 65.0]);
        same_bytes(&noise(9, 9, 1), &heavy, 3, false);
        same_bytes(&noise(9, 9, 1), &heavy.map(|w| -w), 3, false);
    }

    #[test]
    fn random_signed_patterns_never_change_a_byte() {
        let mut seed = 0x9e37_79b9u32;
        let mut next = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            seed >> 8
        };
        let image = colour(29, 23, 9);
        for round in 0..300 {
            let side = [3, 5, 7][round % 3];
            let scale = 1.0 / (1 + next() % 12) as f32;
            let kernel: Vec<f32> = (0..side * side)
                .map(|_| match next() % 3 {
                    0 => ((next() % 7) as f32 - 3.0) * scale,
                    _ => 0.0,
                })
                .collect();
            assert_eq!(
                filter2d(&image, &kernel, side).as_raw(),
                general(&image, &kernel, side).as_raw(),
                "{kernel:?}"
            );
        }
    }

    #[test]
    fn integer_patterns_with_a_unit_of_one_keep_the_bytes() {
        // A sum that needs no multiply, above 255 for bright pixels.
        same_bytes(&noise(21, 17, 4), &[1.0; 9], 3, true);
    }

    #[test]
    fn results_saturate_and_colour_channels_stay_apart() {
        let image = RgbImage::from_pixel(8, 8, Rgb([200, 100, 0]));
        let boost = [0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(filter2d(&image, &boost, 3).get_pixel(3, 3).0, [255, 200, 0]);
        let negate = [0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(filter2d(&image, &negate, 3).get_pixel(3, 3).0, [0, 0, 0]);
    }

    #[test]
    fn the_kernel_is_correlated_not_flipped() {
        let image = GrayImage::from_fn(6, 1, |x, _| Luma([(x * 10) as u8]));
        let right = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        assert_eq!(filter2d(&image, &right, 3).get_pixel(2, 0).0[0], 30);
        assert_eq!(
            filter2d(&GrayImage::new(0, 2), &right, 3),
            GrayImage::new(0, 2)
        );
    }

    #[rstest]
    #[case(2, 4)]
    #[case(3, 8)]
    #[case(0, 0)]
    #[should_panic(expected = "odd side")]
    fn bad_kernels_panic(#[case] side: usize, #[case] len: usize) {
        let _ = filter2d(&noise(4, 4, 1), &vec![0.0; len], side);
    }
}
