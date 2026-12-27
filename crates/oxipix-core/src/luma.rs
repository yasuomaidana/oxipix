//! ITU-R BT.601 luminance shared by `mosaic` and `vectorize`.

mod simd;

use crate::pixels::{pixels, simd::planes_from};
use image::RgbaImage;

/// Calculates ITU-R BT.601 perceived luminance for an RGB triple.
#[inline]
#[must_use]
pub fn rgb_to_luma_u8(r: u8, g: u8, b: u8) -> u8 {
    ((u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114) / 1000) as u8
}

/// Converts an RGBA image into an in-memory grayscale byte buffer, [`rgb_to_luma_u8`] of every pixel.
///
/// With the `parallel` feature, large pictures are split among the threads of the rayon pool.
#[must_use]
pub fn rgba_to_luma_vec(img: &RgbaImage) -> Vec<u8> {
    // SAFETY: `simd::grey` writes the grey level of every pixel it gets.
    let [grey] = unsafe { planes_from(pixels(img), |from, [to]| simd::grey(from, to)) };
    grey
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use image::Rgba;
    use rstest::rstest;

    #[rstest]
    #[case(255, 255, 255, 255)]
    #[case(0, 0, 0, 0)]
    #[case(255, 0, 0, 76)]
    #[case(0, 255, 0, 149)]
    #[case(0, 0, 255, 29)]
    fn luma_matches_bt601_weights(#[case] r: u8, #[case] g: u8, #[case] b: u8, #[case] want: u8) {
        assert_eq!(rgb_to_luma_u8(r, g, b), want);
    }

    #[test]
    fn luma_vec_has_one_byte_per_pixel_and_ignores_alpha() {
        let img = RgbaImage::from_fn(3, 2, |x, _| Rgba([255, 0, 0, (x * 90) as u8]));
        assert_eq!(rgba_to_luma_vec(&img), vec![76; 6]);
    }

    /// The definition with the division, for a picture whose colours are all different from row to row.
    fn by_definition(img: &RgbaImage) -> Vec<u8> {
        let level = |v: &Rgba<u8>| {
            let [r, g, b, _] = v.0.map(u32::from);
            ((299 * r + 587 * g + 114 * b) / 1000) as u8
        };
        img.pixels().map(level).collect()
    }

    fn colours(width: u32, height: u32) -> RgbaImage {
        let bytes = noise(4 * width, height, 7).into_raw();
        RgbaImage::from_raw(width, height, bytes).expect("four bytes per pixel")
    }

    #[test]
    fn every_colour_equals_the_definition() {
        for red in 0..=255 {
            let img = RgbaImage::from_fn(256, 256, |x, y| Rgba([red, x as u8, y as u8, !red]));
            assert_eq!(rgba_to_luma_vec(&img), by_definition(&img), "red {red}");
        }
    }

    /// Widths below one vector, odd ones, whole vectors, and vectors with a tail.
    #[test]
    fn every_width_equals_the_definition() {
        for width in (0..=70).chain([129, 8191, 8192, 8193]) {
            let img = colours(width, 1);
            assert_eq!(rgba_to_luma_vec(&img), by_definition(&img), "{width}");
        }
    }

    #[rstest]
    #[case(1, 0)]
    #[case(301, 203)]
    #[case(8192, 5)]
    fn bands_equal_one_pass(#[case] width: u32, #[case] height: u32) {
        let img = colours(width, height);
        for min in [0, usize::MAX] {
            let grey = with_min_elements(min, || rgba_to_luma_vec(&img));
            assert_eq!(grey, by_definition(&img), "{min}");
        }
    }

    #[test]
    fn bytes_behind_the_picture_are_ignored() {
        let mut bytes = colours(5, 3).into_raw();
        bytes.extend([255; 9]);
        let img = RgbaImage::from_raw(5, 3, bytes).expect("a longer buffer is allowed");
        assert_eq!(rgba_to_luma_vec(&img), by_definition(&img));
    }
}
