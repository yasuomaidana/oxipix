//! The 7x7 Gaussian (sigma 2) that ORB runs on a level before sampling it: a float separable filter, not the
//! fixed-point one of `cv::GaussianBlur` on a whole picture.

use super::super::math::filters_fuse;
use super::simd;
use crate::filter::pyramid::reflect_101;
use image::GrayImage;
use std::ops::Range;

/// The taps from the outer one to the middle one.
pub(in crate::detect::orb) const TAPS: [u32; 4] =
    [0x3d8f_afb1, 0x3e06_387e, 0x3e43_4a39, 0x3e5d_4ae0];

/// Blurs rectangles of a picture. It keeps its buffers, so one value serves every keypoint of a level.
pub(in crate::detect::orb) struct Blurrer {
    fused: bool,
    buffers: Buffers,
}

#[derive(Default)]
pub(in crate::detect::orb) struct Buffers {
    /// One row of the source, three mirrored pixels on each side of the rectangle included.
    line: Vec<f32>,
    /// The rows blurred across, three above and three below the rectangle included.
    across: Vec<f32>,
    sums: Vec<f32>,
    out: Vec<u8>,
}

impl Buffers {
    /// The pixels of the last rectangle blurred.
    #[cfg(test)]
    pub(in crate::detect::orb) fn blurred(&self) -> &[u8] {
        &self.out
    }
}

impl Blurrer {
    pub(in crate::detect::orb) fn new() -> Self {
        Self::with_rounding(filters_fuse())
    }

    fn with_rounding(fused: bool) -> Self {
        Self {
            fused,
            buffers: Buffers::default(),
        }
    }

    /// The blurred pixels of the columns `xs` and rows `ys`, row by row. Both ranges lie inside the picture,
    /// whose borders are mirrored.
    pub(in crate::detect::orb) fn patch(
        &mut self,
        image: &GrayImage,
        xs: Range<usize>,
        ys: Range<usize>,
    ) -> &[u8] {
        let out_len = xs.len() * ys.len();
        self.buffers.out.clear();
        if out_len > 0 {
            simd::run(self.fused, image, xs, ys, &mut self.buffers);
        }
        &self.buffers.out
    }
}

/// `a * b + c`, rounded once when `FUSED`.
#[inline(always)]
fn step<const FUSED: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FUSED { a.mul_add(b, c) } else { a * b + c }
}

/// Fills `line` with row `y` of the picture from three pixels before `xs` to three after it.
#[inline(always)]
fn load(image: &GrayImage, y: usize, xs: &Range<usize>, line: &mut [f32]) {
    let width = image.width() as usize;
    let row = &image.as_raw()[y * width..][..width];
    let at = |i: usize| f32::from(row[reflect_101((xs.start + i) as isize - 3, width)]);
    // The middle needs no mirroring and is copied in one run.
    let left = 3usize.saturating_sub(xs.start);
    let right = (xs.end + 3).min(width) + 3 - xs.start;
    for (i, out) in line.iter_mut().enumerate().take(left) {
        *out = at(i);
    }
    let from = xs.start + left - 3;
    for (out, &v) in line[left..right].iter_mut().zip(&row[from..]) {
        *out = f32::from(v);
    }
    for (i, out) in line.iter_mut().enumerate().skip(right) {
        *out = at(i);
    }
}

/// The horizontal pass of one row: `line` holds three more pixels than `blurred` on each side.
#[inline(always)]
fn blur_across<const FUSED: bool>(line: &[f32], blurred: &mut [f32]) {
    let k = TAPS.map(f32::from_bits);
    let width = blurred.len();
    for (o, &v) in blurred.iter_mut().zip(&line[..width]) {
        *o = k[0] * v;
    }
    for i in 1..7 {
        let tap = k[i.min(6 - i)];
        for (o, &v) in blurred.iter_mut().zip(&line[i..i + width]) {
            *o = step::<FUSED>(tap, v, *o);
        }
    }
}

/// The vertical pass of output row `y`, over the seven rows of `across` around it.
#[inline(always)]
fn blur_down<const FUSED: bool>(across: &[f32], y: usize, sums: &mut [f32], out: &mut [u8]) {
    let k = TAPS.map(f32::from_bits);
    let width = sums.len();
    let row = |i: usize| &across[(y + i) * width..][..width];
    for (sum, &v) in sums.iter_mut().zip(row(3)) {
        *sum = k[3] * v;
    }
    for j in 1..4 {
        let tap = k[3 - j];
        for ((sum, &a), &b) in sums.iter_mut().zip(row(3 + j)).zip(row(3 - j)) {
            *sum = step::<FUSED>(tap, a + b, *sum);
        }
    }
    for (o, &sum) in out.iter_mut().zip(sums.iter()) {
        *o = sum.round_ties_even().clamp(0.0, 255.0) as u8;
    }
}

/// The body of [`Blurrer::patch`], inlined into each instruction set.
#[inline(always)]
pub(in crate::detect::orb) fn patch_with<const FUSED: bool>(
    image: &GrayImage,
    xs: Range<usize>,
    ys: Range<usize>,
    buffers: &mut Buffers,
) {
    let (width, height) = (xs.len(), ys.len());
    let Buffers {
        line,
        across,
        sums,
        out,
    } = buffers;
    line.resize(width + 6, 0.0);
    across.resize(width * (height + 6), 0.0);
    sums.resize(width, 0.0);
    out.resize(width * height, 0);
    for (r, blurred) in across.chunks_exact_mut(width).enumerate() {
        let y = reflect_101((ys.start + r) as isize - 3, image.height() as usize);
        load(image, y, &xs, line);
        blur_across::<FUSED>(line, blurred);
    }
    for (y, line) in out.chunks_exact_mut(width).enumerate() {
        blur_down::<FUSED>(across, y, sums, line);
    }
}

/// The whole blurred picture with the rounding given: fused as on arm64 and on x86_64 with AVX2, or not. For the
/// golden tests.
#[doc(hidden)]
#[must_use]
pub fn blur_with(image: &GrayImage, fused: bool) -> GrayImage {
    let mut blurrer = Blurrer::with_rounding(fused);
    let (width, height) = (image.width() as usize, image.height() as usize);
    let out = blurrer.patch(image, 0..width, 0..height).to_vec();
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
        assert_eq!(blur_with(&image, filters_fuse()), image);
    }

    /// Every pixel of a patch is the pixel of the blurred picture, whichever borders the patch touches.
    #[rstest]
    #[case(true)]
    #[case(false)]
    fn a_patch_is_a_crop_of_the_blurred_picture(#[case] fused: bool) {
        let image = noise(40, 30, 7);
        let dense = blur_with(&image, fused);
        let mut blurrer = Blurrer::with_rounding(fused);
        for (xs, ys) in [
            (0..40, 0..30),
            (0..9, 0..9),
            (31..40, 21..30),
            (13..22, 4..19),
            (5..6, 29..30),
            (7..7, 3..9),
        ] {
            let patch = blurrer.patch(&image, xs.clone(), ys.clone());
            let crop: Vec<u8> = ys
                .flat_map(|y| xs.clone().map(move |x| (x, y)))
                .map(|(x, y)| dense.get_pixel(x as u32, y as u32).0[0])
                .collect();
            assert_eq!(patch, crop);
        }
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
        assert!(blur_with(&GrayImage::new(0, 0), true).is_empty());
    }
}
