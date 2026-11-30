//! Perceptual hashes: `pHash` (DCT) and `dHash` (gradient), 64 bits each.
//!
//! Both read the picture through a bilinear resample with half-pixel centres, like `cv::resize` with
//! `INTER_LINEAR`: only four source pixels are read per output pixel, so the cost is the same for a thumbnail
//! and for a 9-megapixel page. [`phash`] is OpenCV's `img_hash::PHash`: resample to 32x32, take the 2-D
//! orthonormal DCT-II, keep the top-left 8x8 coefficients with the DC term zeroed, and set a bit where a
//! coefficient is above the mean of those 64. [`dhash`] resamples to 9x8 and sets a bit where a pixel is
//! brighter than its right neighbour.
//!
//! Bit `row * 8 + col` of the result is `1 << (row * 8 + col)`, so a [`phash`] equals
//! `u64::from_le_bytes` of the 8 bytes `img_hash::PHash` returns. Compare two hashes with
//! [`hamming_distance`]: a few bits apart means the same picture.

use image::GrayImage;
use std::sync::OnceLock;

/// Side of the square the picture is resampled to before the DCT.
const DCT_SIDE: usize = 32;
/// Side of the block of DCT coefficients that is kept.
const KEPT: usize = 8;
/// A coefficient must beat the mean by this much to set its bit, so that the rounding noise of a flat
/// picture (whose coefficients are all equal) does not set bits at random. Real coefficients are in the
/// hundreds or thousands.
const TIE: f32 = 1e-3;

/// Number of bits in which the hashes `a` and `b` differ.
///
/// # Examples
///
/// ```
/// use oxipix::imgproc::hash::hamming_distance;
///
/// assert_eq!(hamming_distance(0b1010, 0b0110), 2);
/// assert_eq!(hamming_distance(u64::MAX, 0), 64);
/// ```
#[must_use]
pub fn hamming_distance(a: u64, b: u64) -> u32 {
    (a ^ b).count_ones()
}

/// The picture resampled to `W` x `H` with bilinear weights, rounded to whole grey levels.
fn resample<const W: usize, const H: usize>(image: &GrayImage) -> [[f32; W]; H] {
    let (sw, sh) = (image.width() as usize, image.height() as usize);
    let raw = image.as_raw();
    let axis = |dst: usize, src: usize, n: usize| {
        let at = ((dst as f32 + 0.5) * src as f32 / n as f32 - 0.5).max(0.0);
        let first = (at as usize).min(src - 1);
        (first, (first + 1).min(src - 1), at - first as f32)
    };
    let cols: [(usize, usize, f32); W] = std::array::from_fn(|x| axis(x, sw, W));
    let mut out = [[0.0; W]; H];
    for (y, out_row) in out.iter_mut().enumerate() {
        let (y0, y1, wy) = axis(y, sh, H);
        let (row0, row1) = (&raw[y0 * sw..(y0 + 1) * sw], &raw[y1 * sw..(y1 + 1) * sw]);
        for (out_px, &(x0, x1, wx)) in out_row.iter_mut().zip(&cols) {
            let top = f32::from(row0[x0]) * (1.0 - wx) + f32::from(row0[x1]) * wx;
            let bottom = f32::from(row1[x0]) * (1.0 - wx) + f32::from(row1[x1]) * wx;
            *out_px = (top * (1.0 - wy) + bottom * wy).round();
        }
    }
    out
}

/// The first `KEPT` rows of the orthonormal DCT-II basis for `DCT_SIDE` samples.
fn dct_basis() -> &'static [[f32; DCT_SIDE]; KEPT] {
    static BASIS: OnceLock<[[f32; DCT_SIDE]; KEPT]> = OnceLock::new();
    BASIS.get_or_init(|| {
        let n = DCT_SIDE as f32;
        std::array::from_fn(|k| {
            let scale = if k == 0 {
                (1.0 / n).sqrt()
            } else {
                (2.0 / n).sqrt()
            };
            std::array::from_fn(|i| {
                scale * (std::f32::consts::PI * (2 * i + 1) as f32 * k as f32 / (2.0 * n)).cos()
            })
        })
    })
}

/// The top-left `KEPT` x `KEPT` block of the 2-D DCT of a `DCT_SIDE` x `DCT_SIDE` picture.
fn low_frequencies(px: &[[f32; DCT_SIDE]; DCT_SIDE]) -> [[f32; KEPT]; KEPT] {
    let basis = dct_basis();
    let rows: [[f32; KEPT]; DCT_SIDE] = std::array::from_fn(|y| {
        std::array::from_fn(|kx| px[y].iter().zip(&basis[kx]).map(|(p, b)| p * b).sum())
    });
    std::array::from_fn(|ky| {
        std::array::from_fn(|kx| {
            rows.iter()
                .zip(&basis[ky])
                .map(|(row, b)| row[kx] * b)
                .sum()
        })
    })
}

/// 64-bit DCT perceptual hash, the same as OpenCV's `img_hash::PHash`.
///
/// An empty picture hashes to `0`. Bit `row * 8 + col` is set when the DCT coefficient at that position is
/// above the mean of the 64 low-frequency coefficients (the DC coefficient counts as `0`).
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix::imgproc::hash::{hamming_distance, phash};
///
/// let page = GrayImage::from_fn(200, 100, |x, _| Luma([if x < 100 { 220 } else { 30 }]));
/// let brighter = GrayImage::from_fn(200, 100, |x, _| Luma([if x < 100 { 240 } else { 50 }]));
/// assert!(hamming_distance(phash(&page), phash(&brighter)) <= 2);
/// ```
#[must_use]
pub fn phash(image: &GrayImage) -> u64 {
    if image.width() == 0 || image.height() == 0 {
        return 0;
    }
    let mut coef = low_frequencies(&resample::<DCT_SIDE, DCT_SIDE>(image));
    coef[0][0] = 0.0;
    let mean = coef.iter().flatten().sum::<f32>() / (KEPT * KEPT) as f32;
    coef.iter()
        .flatten()
        .enumerate()
        .fold(0, |bits, (i, &c)| bits | (u64::from(c > mean + TIE) << i))
}

/// 64-bit gradient hash: bit `row * 8 + col` is set when pixel `col` of the 9x8 thumbnail is brighter than
/// pixel `col + 1` of the same row.
///
/// An empty picture hashes to `0`.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix::imgproc::hash::dhash;
///
/// // Brightness falls from left to right, so every pixel beats its right neighbour.
/// let ramp = GrayImage::from_fn(90, 80, |x, _| Luma([255 - x as u8]));
/// assert_eq!(dhash(&ramp), u64::MAX);
/// ```
#[must_use]
pub fn dhash(image: &GrayImage) -> u64 {
    if image.width() == 0 || image.height() == 0 {
        return 0;
    }
    let px = resample::<9, 8>(image);
    px.iter()
        .flat_map(|row| row.windows(2).map(|pair| pair[0] > pair[1]))
        .enumerate()
        .fold(0, |bits, (i, set)| bits | (u64::from(set) << i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgproc::testing::noise;
    use image::Luma;
    use rstest::rstest;

    /// Hashes of `noise(w, h, seed)` as produced by OpenCV 5.1.0: `img_hash::PHash` for the first, and
    /// `cv::resize(INTER_LINEAR_EXACT)` to 9x8 followed by a left-greater-than-right test for the second.
    #[rstest]
    #[case::small(64, 64, 1, 0xa023_6cbd_b7ab_8b8d, 0x1598_a927_52ac_6da9)]
    #[case::medium(640, 480, 3, 0x34a2_747f_fc35_4859, 0xb9c9_d569_ce65_256a)]
    #[case::large(1920, 1080, 5, 0x9be4_b9a9_4936_3b8b, 0x392b_e814_7558_154d)]
    fn hashes_equal_opencv(
        #[case] w: u32,
        #[case] h: u32,
        #[case] seed: u32,
        #[case] phash_expected: u64,
        #[case] dhash_expected: u64,
    ) {
        let img = noise(w, h, seed);
        assert_eq!(phash(&img), phash_expected);
        assert_eq!(dhash(&img), dhash_expected);
    }

    #[rstest]
    #[case::none(0, 0)]
    #[case::no_rows(7, 0)]
    #[case::no_columns(0, 7)]
    fn empty_pictures_hash_to_zero(#[case] w: u32, #[case] h: u32) {
        let img = GrayImage::new(w, h);
        assert_eq!((phash(&img), dhash(&img)), (0, 0));
    }

    #[rstest]
    #[case::one_pixel(1, 1)]
    #[case::one_row(100, 1)]
    #[case::one_column(1, 100)]
    fn flat_pictures_of_any_shape_hash_to_zero(#[case] w: u32, #[case] h: u32) {
        let img = GrayImage::from_pixel(w, h, Luma([90]));
        assert_eq!((phash(&img), dhash(&img)), (0, 0));
    }

    #[rstest]
    #[case::falling(|x: u32| 255 - x as u8, u64::MAX)]
    #[case::rising(|x: u32| x as u8, 0)]
    fn dhash_of_a_ramp_is_all_or_nothing(#[case] level: fn(u32) -> u8, #[case] expected: u64) {
        let img = GrayImage::from_fn(90, 80, |x, _| Luma([level(x)]));
        assert_eq!(dhash(&img), expected);
    }

    #[test]
    fn phash_survives_a_brightness_shift_but_not_a_different_picture() {
        let img = noise(200, 150, 4);
        let brighter = GrayImage::from_fn(200, 150, |x, y| {
            Luma([img.get_pixel(x, y).0[0].saturating_add(15)])
        });
        assert!(hamming_distance(phash(&img), phash(&brighter)) <= 4);
        assert!(hamming_distance(phash(&img), phash(&noise(200, 150, 5))) > 12);
    }

    #[rstest]
    #[case(0, 0, 0)]
    #[case(0b1010, 0b0110, 2)]
    #[case(u64::MAX, 0, 64)]
    #[case(u64::MAX, u64::MAX, 0)]
    fn hamming_distance_counts_differing_bits(#[case] a: u64, #[case] b: u64, #[case] d: u32) {
        assert_eq!(hamming_distance(a, b), d);
    }
}
