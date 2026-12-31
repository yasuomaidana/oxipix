//! Erosion with a chosen rule for the positions outside the picture.

use super::erode;
use image::GrayImage;

/// What the positions outside the picture count as in [`erode_with_border`].
///
/// More rules may be added, so a `match` on it outside this crate needs a wildcard arm.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Border {
    /// They do not take part, as in [`erode`]: a shape that touches the frame is not eroded from the frame.
    #[default]
    Ignored,
    /// They have the value 0: a shape that touches the frame is eroded from the frame as from any other edge.
    Empty,
}

/// Erosion with a border rule: the minimum over the `(2 * rx + 1) x (2 * ry + 1)` window around every pixel, in which
/// the positions outside the picture count as `border` says.
///
/// With [`Border::Ignored`] this is [`erode`]. With [`Border::Empty`] a pixel of a mask stays set only if the whole
/// window around it is inside the picture and set, as `cv::erode` gives with a constant border of 0. The two rules are
/// equal wherever the window lies inside the picture; with [`Border::Empty`] every other pixel is 0.
///
/// - Equal radii `rx = ry = n` erode by a square of `2 * n + 1` pixels a side.
/// - Radii of 0 give the picture unchanged, with either rule.
/// - With [`Border::Empty`] a picture narrower than `2 * rx + 1` or lower than `2 * ry + 1` pixels becomes all 0.
/// - A picture with zero width or height gives a picture of the same size.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::morph::{Border, erode_with_border};
///
/// // A 4 x 4 square in the corner of an 8 x 8 mask, eroded by a square of 3 x 3 pixels.
/// let mask = GrayImage::from_fn(8, 8, |x, y| Luma([if x < 4 && y < 4 { 255 } else { 0 }]));
/// let left = |border| {
///     let eroded = erode_with_border(&mask, 1, 1, border);
///     eroded.iter().filter(|value| **value == 255).count()
/// };
///
/// // Only the two edges inside the picture move: 3 x 3 pixels stay.
/// assert_eq!(left(Border::Ignored), 9);
/// // The two edges along the frame move too: 2 x 2 pixels stay.
/// assert_eq!(left(Border::Empty), 4);
/// ```
#[must_use]
pub fn erode_with_border(image: &GrayImage, rx: u32, ry: u32, border: Border) -> GrayImage {
    let mut eroded = erode(image, rx, ry);
    if border == Border::Empty {
        clear_frame(&mut eroded, rx as usize, ry as usize);
    }
    eroded
}

/// Sets the outermost `rx` columns and `ry` rows on each side to 0: the pixels whose window leaves the picture.
fn clear_frame(image: &mut GrayImage, rx: usize, ry: usize) {
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width == 0 {
        return;
    }
    let side = rx.min(width);
    let rows = ry..height.saturating_sub(ry);
    for (y, row) in image.chunks_exact_mut(width).enumerate() {
        if rows.contains(&y) {
            row[..side].fill(0);
            row[width - side..].fill(0);
        } else {
            row.fill(0);
        }
    }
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
    fn direct(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
        let (rx, ry) = (i64::from(rx), i64::from(ry));
        let value = |x: i64, y: i64| {
            let place = u32::try_from(x).ok().zip(u32::try_from(y).ok());
            place
                .and_then(|(x, y)| image.get_pixel_checked(x, y))
                .map_or(0, |pixel| pixel.0[0])
        };
        GrayImage::from_fn(image.width(), image.height(), |x, y| {
            let (x, y) = (i64::from(x), i64::from(y));
            let window = (y - ry..=y + ry).flat_map(|v| (x - rx..=x + rx).map(move |u| (u, v)));
            Luma([window.map(|(u, v)| value(u, v)).min().unwrap()])
        })
    }

    #[rstest]
    fn a_full_picture_loses_the_radii_on_each_side(
        #[values((1, 1), (8, 8), (9, 4), (5, 40), (0, 3), (3, 0))] size: (u32, u32),
        #[values(0, 1, 4, 20, u32::MAX)] rx: u32,
        #[values(0, 1, 4, 20, u32::MAX)] ry: u32,
    ) {
        let full = GrayImage::from_pixel(size.0, size.1, Luma([9]));
        let left = |side: u32, n: u32| side.saturating_sub(n.saturating_mul(2)) as usize;
        let eroded = erode_with_border(&full, rx, ry, Border::Empty);
        assert_eq!(eroded.dimensions(), size);
        assert_eq!(count(&eroded), left(size.0, rx) * left(size.1, ry));
    }

    #[rstest]
    fn it_equals_the_direct_window(
        #[values((1, 1), (17, 13), (33, 40), (6, 50))] size: (u32, u32),
        #[values(0, 1, 3, 8, 16)] rx: u32,
        #[values(0, 1, 3, 8, 16)] ry: u32,
    ) {
        // No pixel is 0, so every 0 in the result comes from outside the picture.
        let mut image = noise(size.0, size.1, 7);
        image.iter_mut().for_each(|value| *value |= 1);
        let eroded = erode_with_border(&image, rx, ry, Border::Empty);
        assert_eq!(eroded, direct(&image, rx, ry));
    }

    #[test]
    fn away_from_the_frame_it_equals_the_other_rule() {
        let shape = noise(20, 14, 3);
        let mut mask = GrayImage::new(28, 22);
        image::imageops::replace(&mut mask, &shape, 4, 4);
        mask.iter_mut()
            .for_each(|value| *value = u8::from(*value > 20));
        let eroded = erode_with_border(&mask, 1, 1, Border::Empty);
        assert!(count(&eroded) > 0);
        assert_eq!(eroded, erode(&mask, 1, 1));
        assert_eq!(
            erode_with_border(&mask, 3, 3, Border::Empty),
            erode(&mask, 3, 3)
        );
    }
}
