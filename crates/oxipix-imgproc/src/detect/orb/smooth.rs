//! The 7x7 Gaussian (sigma 2) that ORB runs on a level before sampling it: a float separable filter, not the
//! fixed-point one of `cv::GaussianBlur` on a whole picture.

use super::math::filters_fuse;
use crate::filter::pyramid::reflect_101;
use image::GrayImage;

/// The taps from the outer one to the middle one.
const TAPS: [u32; 4] = [0x3d8f_afb1, 0x3e06_387e, 0x3e43_4a39, 0x3e5d_4ae0];

/// The blurred picture, borders mirrored.
pub(super) fn blur(image: &GrayImage) -> GrayImage {
    blur_with(image, filters_fuse())
}

/// [`blur`] with the rounding given: fused as on arm64 and on x86_64 with AVX2, or not. For the golden tests.
#[doc(hidden)]
#[must_use]
pub fn blur_with(image: &GrayImage, fused: bool) -> GrayImage {
    if image.is_empty() {
        return image.clone();
    }
    let step = move |a: f32, b: f32, c: f32| if fused { a.mul_add(b, c) } else { a * b + c };
    let (width, height) = (image.width() as usize, image.height() as usize);
    let k = TAPS.map(f32::from_bits);
    let pixels = image.as_raw();
    let mut across = vec![0.0f32; width * height];
    for (row, out) in pixels
        .chunks_exact(width)
        .zip(across.chunks_exact_mut(width))
    {
        for (x, o) in out.iter_mut().enumerate() {
            let at = |i: usize| f32::from(row[reflect_101(x as isize + i as isize - 3, width)]);
            *o = (1..7).fold(k[0] * at(0), |sum, i| step(k[i.min(6 - i)], at(i), sum));
        }
    }
    let row = |y: isize| &across[reflect_101(y, height) * width..][..width];
    let mut out = vec![0u8; width * height];
    for (y, line) in out.chunks_exact_mut(width).enumerate() {
        let y = y as isize;
        let rows: [&[f32]; 7] = std::array::from_fn(|i| row(y + i as isize - 3));
        for (x, o) in line.iter_mut().enumerate() {
            let sum = (1..4).fold(k[3] * rows[3][x], |sum, j| {
                step(k[3 - j], rows[3 + j][x] + rows[3 - j][x], sum)
            });
            *o = sum.round_ties_even().clamp(0.0, 255.0) as u8;
        }
    }
    GrayImage::from_raw(image.width(), image.height(), out).expect("one byte per pixel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::Luma;
    use rstest::rstest;

    #[rstest]
    #[case(1, 1)]
    #[case(2, 3)]
    #[case(31, 9)]
    fn a_uniform_picture_stays_uniform(#[case] w: u32, #[case] h: u32) {
        let image = GrayImage::from_pixel(w, h, Luma([200]));
        assert_eq!(blur(&image), image);
    }

    #[test]
    fn fused_and_plain_rounding_give_nearly_the_same_picture() {
        let image = noise(64, 48, 3);
        let (fused, plain) = (blur_with(&image, true), blur_with(&image, false));
        assert!(
            fused
                .iter()
                .zip(plain.iter())
                .all(|(a, b)| a.abs_diff(*b) <= 1)
        );
        assert!(blur(&GrayImage::new(0, 0)).is_empty());
    }
}
