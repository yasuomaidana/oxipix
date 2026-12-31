//! The band along the edge of a mask: its dilation without its erosion.

use super::{Border, dilate, erode_with_border};
use image::GrayImage;

/// Value of the pixels that [`edge_band`] sets.
const SET: u8 = 255;

/// The band along the edge of a mask, `outer` pixels wide outside the edge and `inner` pixels wide inside it.
///
/// Every non-zero pixel of `mask` is set. The result has the same size: the mask dilated by a square window of
/// `(2 * outer + 1) x (2 * outer + 1)` pixels, minus the mask eroded by a square window of
/// `(2 * inner + 1) x (2 * inner + 1)` pixels. A pixel is 255 when it is set in the dilation and not set in the erosion,
/// and 0 otherwise. On a straight edge away from the frame the band is `outer + inner` pixels across.
///
/// For both steps, pixels outside the picture count as not set. A shape that touches the frame is therefore eroded from
/// the frame too ([`Border::Empty`]), unlike with [`erode`](super::erode), and the dilation is cut at the frame.
///
/// - `outer = 0` gives the inner band only, `inner = 0` the outer band only, and nothing is set when both are 0.
/// - A mask with nothing set gives nothing set.
/// - A shape narrower than `2 * inner + 1` pixels has an empty erosion: the band is the whole dilation.
/// - A picture with zero width or height gives a picture of the same size.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::morph::edge_band;
///
/// let count = |band: GrayImage| band.iter().filter(|value| **value == 255).count();
///
/// // A 6 x 5 rectangle away from the frame: the dilation has 8 x 7 = 56 pixels, the erosion 4 x 3 = 12.
/// let away = GrayImage::from_fn(12, 11, |x, y| {
///     Luma([u8::from((3..9).contains(&x) && (3..8).contains(&y))])
/// });
/// assert_eq!(count(edge_band(&away, 1, 1)), 56 - 12);
///
/// // A 4 x 4 square in the corner of the picture: the dilation is cut at the frame, 5 x 5 = 25 pixels, and the
/// // erosion takes the pixels along the frame too, which leaves 2 x 2 = 4.
/// let corner = GrayImage::from_fn(8, 8, |x, y| Luma([u8::from(x < 4 && y < 4)]));
/// assert_eq!(count(edge_band(&corner, 1, 1)), 25 - 4);
/// ```
#[must_use]
pub fn edge_band(mask: &GrayImage, outer: u32, inner: u32) -> GrayImage {
    let mut band = dilate(mask, outer, outer);
    let eroded = erode_with_border(mask, inner, inner, Border::Empty);
    for (value, kept) in band.iter_mut().zip(eroded.iter()) {
        *value = if *value != 0 && *kept == 0 { SET } else { 0 };
    }
    band
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{noise, with_min_elements};
    use image::Luma;
    use rstest::rstest;

    /// A picture of the size `size` with the pixels of the rectangle `(left, top, width, height)` set.
    fn rectangle(size: (u32, u32), rect: (u32, u32, u32, u32)) -> GrayImage {
        GrayImage::from_fn(size.0, size.1, |x, y| {
            let inside = (rect.0..rect.0 + rect.2).contains(&x);
            Luma([u8::from(inside && (rect.1..rect.1 + rect.3).contains(&y))])
        })
    }

    /// Number of set pixels, all of which hold [`SET`].
    fn count(band: &GrayImage) -> usize {
        assert!(band.iter().all(|value| [0, SET].contains(value)));
        band.iter().filter(|value| **value == SET).count()
    }

    /// A random mask with about `share` of 256 pixels set, to different values.
    fn random(size: (u32, u32), share: u8, seed: u32) -> GrayImage {
        let mut mask = noise(size.0, size.1, seed);
        mask.iter_mut()
            .for_each(|value| *value = share.saturating_sub(*value));
        mask
    }

    /// The definition, pixel by pixel: some position of the outer window is set and not all of the inner one are.
    fn direct(mask: &GrayImage, outer: u32, inner: u32) -> GrayImage {
        let set = |x: i64, y: i64| {
            let place = u32::try_from(x).ok().zip(u32::try_from(y).ok());
            place
                .and_then(|(x, y)| mask.get_pixel_checked(x, y))
                .is_some_and(|pixel| pixel.0[0] != 0)
        };
        GrayImage::from_fn(mask.width(), mask.height(), |x, y| {
            let window = |n: u32| {
                let (n, x, y) = (i64::from(n), i64::from(x), i64::from(y));
                (y - n..=y + n).flat_map(move |v| (x - n..=x + n).map(move |u| (u, v)))
            };
            let dilated = window(outer).any(|(u, v)| set(u, v));
            let eroded = window(inner).all(|(u, v)| set(u, v));
            Luma([if dilated && !eroded { SET } else { 0 }])
        })
    }

    /// Criteria: the known pixel counts, and the edge cases that have one.
    #[rstest]
    #[case::rectangle_away_from_the_frame((12, 11), (3, 3, 6, 5), (1, 1), 56 - 12)]
    #[case::square_in_the_corner((8, 8), (0, 0, 4, 4), (1, 1), 25 - 4)]
    #[case::square_in_the_corner_inner_only((8, 8), (0, 0, 4, 4), (0, 1), 12)]
    #[case::square_in_the_corner_outer_only((8, 8), (0, 0, 4, 4), (1, 0), 9)]
    #[case::line_with_an_empty_erosion((16, 7), (3, 3, 10, 1), (2, 1), 5 * 14)]
    #[case::every_pixel_set((8, 8), (0, 0, 8, 8), (0, 1), 64 - 36)]
    #[case::both_widths_zero((8, 8), (2, 2, 4, 4), (0, 0), 0)]
    #[case::nothing_set((8, 8), (0, 0, 0, 0), (2, 2), 0)]
    #[case::widths_beyond_the_picture((8, 6), (2, 2, 1, 1), (u32::MAX, u32::MAX), 48)]
    fn known_counts(
        #[case] size: (u32, u32),
        #[case] rect: (u32, u32, u32, u32),
        #[case] (outer, inner): (u32, u32),
        #[case] expected: usize,
    ) {
        assert_eq!(
            count(&edge_band(&rectangle(size, rect), outer, inner)),
            expected
        );
    }

    /// On a straight edge the band is `outer` pixels wide outside the edge and `inner` inside it.
    #[rstest]
    fn a_straight_edge_has_both_widths(
        #[values(0, 1, 4)] outer: u32,
        #[values(0, 1, 5)] inner: u32,
    ) {
        let mask = rectangle((40, 41), (20, 0, 20, 41));
        let band = edge_band(&mask, outer, inner);
        let across: Vec<u32> = (0..30)
            .filter(|x| band.get_pixel(*x, 20).0[0] == SET)
            .collect();
        assert_eq!(across, (20 - outer..20 + inner).collect::<Vec<_>>());
    }

    #[rstest]
    fn an_empty_picture_keeps_its_size(#[values((0, 0), (0, 5), (5, 0))] size: (u32, u32)) {
        let band = edge_band(&GrayImage::new(size.0, size.1), 1, 1);
        assert_eq!(band.dimensions(), size);
    }

    /// Criterion: for random masks and widths the band is the dilation minus the erosion, pixel by pixel.
    #[rstest]
    fn it_equals_the_definition_on_random_masks(
        #[values((1, 1), (7, 30), (33, 12), (40, 41))] size: (u32, u32),
        #[values(2, 60, 200, 254)] share: u8,
        #[values(0, 1, 2, 5, 17)] outer: u32,
        #[values(0, 1, 2, 5, 17)] inner: u32,
    ) {
        let mask = random(size, share, 31 * outer + inner + u32::from(share));
        assert_eq!(edge_band(&mask, outer, inner), direct(&mask, outer, inner));
    }

    /// Criterion: equal inputs give identical results on every platform. The number was computed once; every platform
    /// the tests run on must reproduce it, on one thread and in bands of rows.
    #[test]
    fn the_result_is_the_same_on_every_platform() {
        let mask = random((97, 301), 230, 5);
        let hash = |band: GrayImage| {
            band.iter().fold(0xCBF2_9CE4_8422_2325_u64, |hash, value| {
                (hash ^ u64::from(*value)).wrapping_mul(0x0100_0000_01B3)
            })
        };
        let banded = with_min_elements(0, || edge_band(&mask, 1, 1));
        assert_eq!(banded, direct(&mask, 1, 1));
        assert_eq!(hash(banded), 5_396_674_465_007_821_268);
        assert_eq!(hash(edge_band(&mask, 1, 1)), 5_396_674_465_007_821_268);
    }
}
