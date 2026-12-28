//! Erosion with a square window where every position outside the picture counts as 0.

use super::erode;
use image::GrayImage;

/// Erosion: the minimum over the `(2 * n + 1) x (2 * n + 1)` window around every pixel, in which every position
/// outside the picture has the value 0.
///
/// In a mask a pixel stays set only if the whole window around it is inside the picture and set: a shape that touches
/// the frame is eroded from the frame as from any other edge. [`erode`] leaves the positions outside the picture out
/// instead. The two are equal wherever the window lies inside the picture, and here every other pixel is 0.
///
/// `n = 0` gives the picture unchanged, a picture narrower or lower than `2 * n + 1` pixels becomes all 0, and one of
/// zero width or height is returned as it is.
#[must_use]
pub(crate) fn erode_empty_outside(image: &GrayImage, n: u32) -> GrayImage {
    let mut eroded = erode(image, n, n);
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width == 0 {
        return eroded;
    }
    let n = n as usize;
    let side = n.min(width);
    let rows = n..height.saturating_sub(n);
    for (y, row) in eroded.chunks_exact_mut(width).enumerate() {
        if rows.contains(&y) {
            row[..side].fill(0);
            row[width - side..].fill(0);
        } else {
            row.fill(0);
        }
    }
    eroded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::Luma;
    use rstest::rstest;

    fn count(image: &GrayImage) -> usize {
        image.iter().filter(|value| **value != 0).count()
    }

    /// The minimum of the window around every pixel, read position by position.
    fn direct(image: &GrayImage, n: u32) -> GrayImage {
        let n = i64::from(n);
        let value = |x: i64, y: i64| {
            let place = u32::try_from(x).ok().zip(u32::try_from(y).ok());
            place
                .and_then(|(x, y)| image.get_pixel_checked(x, y))
                .map_or(0, |pixel| pixel.0[0])
        };
        GrayImage::from_fn(image.width(), image.height(), |x, y| {
            let (x, y) = (i64::from(x), i64::from(y));
            let window = (y - n..=y + n).flat_map(|v| (x - n..=x + n).map(move |u| (u, v)));
            Luma([window.map(|(u, v)| value(u, v)).min().unwrap()])
        })
    }

    /// A 4 x 4 square in the corner of an 8 x 8 picture: the rule of `erode` keeps 9 pixels.
    #[test]
    fn a_square_in_the_corner_is_eroded_from_the_frame() {
        let mask = GrayImage::from_fn(8, 8, |x, y| Luma([u8::from(x < 4 && y < 4)]));
        assert_eq!(count(&erode_empty_outside(&mask, 1)), 4);
        assert_eq!(count(&erode(&mask, 1, 1)), 9);
    }

    #[rstest]
    fn a_full_picture_loses_n_pixels_on_each_side(
        #[values((1, 1), (8, 8), (9, 4), (5, 40), (0, 3), (3, 0))] size: (u32, u32),
        #[values(0, 1, 2, 4, 20, u32::MAX)] n: u32,
    ) {
        let full = GrayImage::from_pixel(size.0, size.1, Luma([9]));
        let left = |side: u32| side.saturating_sub(n.saturating_mul(2)) as usize;
        let eroded = erode_empty_outside(&full, n);
        assert_eq!(eroded.dimensions(), size);
        assert_eq!(count(&eroded), left(size.0) * left(size.1));
    }

    #[rstest]
    fn it_equals_the_direct_window(
        #[values((1, 1), (17, 13), (33, 40), (6, 50))] size: (u32, u32),
        #[values(0, 1, 2, 3, 8, 16)] n: u32,
    ) {
        // No pixel is 0, so every 0 in the result comes from outside the picture.
        let mut image = noise(size.0, size.1, 7);
        image.iter_mut().for_each(|value| *value |= 1);
        assert_eq!(erode_empty_outside(&image, n), direct(&image, n));
    }

    #[test]
    fn away_from_the_frame_it_equals_the_other_rule() {
        let shape = noise(20, 14, 3);
        let mut mask = GrayImage::new(28, 22);
        image::imageops::replace(&mut mask, &shape, 4, 4);
        mask.iter_mut()
            .for_each(|value| *value = u8::from(*value > 20));
        let eroded = erode_empty_outside(&mask, 1);
        assert!(count(&eroded) > 0);
        assert_eq!(eroded, erode(&mask, 1, 1));
        assert_eq!(erode_empty_outside(&mask, 3), erode(&mask, 3, 3));
    }
}
