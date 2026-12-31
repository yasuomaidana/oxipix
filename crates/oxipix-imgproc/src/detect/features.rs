//! FAST-9 corners, BRIEF descriptors and Hamming matching.
//!
//! [`fast`] returns what OpenCV's `cv::FAST` (`TYPE_9_16`) returns: the same corners, responses and order, with
//! or without non-max suppression. A pixel is a corner when nine contiguous pixels of the 16-pixel ring (the
//! arc may wrap from index 15 back to 0) are all brighter than it by more than the threshold, or all darker.
//! BRIEF compares 5x5 box means at fixed pairs of points inside a 31x31 patch, read from an integral image,
//! and packs the 256 results into four words.

use super::fast as kernel;
use image::GrayImage;

/// The 16 ring offsets `(dx, dy)` of radius 3, clockwise from the bottom.
pub(super) const RING: [(isize, isize); 16] = [
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 1),
    (3, 0),
    (3, -1),
    (2, -2),
    (1, -3),
    (0, -3),
    (-1, -3),
    (-2, -2),
    (-3, -1),
    (-3, 0),
    (-3, 1),
    (-2, 2),
    (-1, 3),
];

/// Keypoints must be this many pixels inside the picture for the 31x31 patch to fit.
pub const MARGIN: u32 = 17;

/// A detected corner and its strength.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Corner {
    /// Column.
    pub x: u32,
    /// Row.
    pub y: u32,
    /// OpenCV's FAST response: the largest threshold at which the pixel is still a corner.
    pub score: u32,
}

/// `cv::FAST(image, threshold, nonmaxSuppression, TYPE_9_16)`: corners in raster order.
///
/// With `non_max_suppression` a corner is kept when its score is strictly above the scores of all eight
/// neighbours (equal neighbours remove each other) and `score` is the response. Without it every corner is
/// returned with `score` 0, as OpenCV does; use [`fast9`] when the scores of all corners are wanted. Pictures
/// narrower or lower than 7 pixels have no corners.
#[must_use]
pub fn fast(image: &GrayImage, threshold: u8, non_max_suppression: bool) -> Vec<Corner> {
    let size = (image.width() as usize, image.height() as usize);
    let mut corners = kernel::detect(image.as_raw(), size, threshold, non_max_suppression);
    if !non_max_suppression {
        corners.iter_mut().for_each(|c| c.score = 0);
    }
    corners
}

/// Every FAST-9 corner with its score, in raster order, before non-max suppression.
#[must_use]
pub fn fast9(image: &GrayImage, threshold: u8) -> Vec<Corner> {
    let size = (image.width() as usize, image.height() as usize);
    kernel::detect(image.as_raw(), size, threshold, false)
}

/// Keeps the corners whose score is strictly above the scores of all eight neighbours; places without a corner
/// count as 0. `suppress_non_max(&fast9(image, t), w, h)` equals `fast(image, t, true)`, which is faster.
#[must_use]
pub fn suppress_non_max(corners: &[Corner], width: u32, height: u32) -> Vec<Corner> {
    let mut plane = vec![0u32; width as usize * height as usize];
    corners
        .iter()
        .for_each(|c| plane[(c.y * width + c.x) as usize] = c.score);
    let score_at = |x: u32, y: u32| plane[(y * width + x) as usize];
    let beats = |c: &Corner| {
        let columns = c.x.saturating_sub(1)..(c.x + 2).min(width);
        (c.y.saturating_sub(1)..(c.y + 2).min(height))
            .flat_map(|y| columns.clone().map(move |x| (x, y)))
            .filter(|&at| at != (c.x, c.y))
            .all(|(x, y)| score_at(x, y) < c.score)
    };
    corners
        .iter()
        .copied()
        .filter(|c| c.score > 0 && beats(c))
        .collect()
}

/// The `max` strongest corners, strongest first, breaking ties in raster order `(y, x)`.
#[must_use]
pub fn strongest(mut corners: Vec<Corner>, max: usize) -> Vec<Corner> {
    let cmp = |a: &Corner, b: &Corner| b.score.cmp(&a.score).then((a.y, a.x).cmp(&(b.y, b.x)));
    if corners.len() > max {
        corners.select_nth_unstable_by(max, cmp);
        corners.truncate(max);
    }
    corners.sort_by(cmp);
    corners
}

/// A BRIEF test: two points `(x0, y0, x1, y1)` inside the 31x31 patch.
pub type Pair = (u32, u32, u32, u32);

/// A 256-bit descriptor.
pub type Descriptor = [u64; 4];

/// Summed-area table of a picture.
struct Integral {
    width: usize,
    height: usize,
    sums: Vec<u32>,
}

impl Integral {
    fn new(image: &GrayImage) -> Self {
        let (width, height) = (image.width() as usize, image.height() as usize);
        let stride = width + 1;
        let mut sums = vec![0u32; stride * (height + 1)];
        let rows = image.as_raw().chunks_exact(width.max(1));
        for (y, row) in rows.enumerate() {
            let (above, below) = sums[y * stride..(y + 2) * stride].split_at_mut(stride);
            let mut run = 0u32;
            for ((out, up), p) in below[1..].iter_mut().zip(&above[1..]).zip(row) {
                run += u32::from(*p);
                *out = up + run;
            }
        }
        Self {
            width,
            height,
            sums,
        }
    }

    /// Mean (rounded down) of the 5x5 box centred on `(x, y)`, clipped to the picture.
    fn mean5(&self, x: usize, y: usize) -> u32 {
        let (x0, y0) = (x.saturating_sub(2), y.saturating_sub(2));
        let (x1, y1) = ((x + 3).min(self.width), (y + 3).min(self.height));
        let at = |px: usize, py: usize| self.sums[py * (self.width + 1) + px];
        let sum = at(x1, y1) + at(x0, y0) - at(x1, y0) - at(x0, y1);
        match ((x1 - x0) * (y1 - y0)) as u32 {
            // The usual, unclipped box: a division by a constant compiles to a multiplication.
            25 => sum / 25,
            area => sum / area,
        }
    }
}

/// Descriptors of the keypoints (at least [`MARGIN`] pixels from every edge): bit `i` is set when the mean
/// around the first point of pair `i` is smaller than around the second. At most 256 pairs are used.
#[must_use]
pub fn brief(image: &GrayImage, points: &[(u32, u32)], pairs: &[Pair]) -> Vec<Descriptor> {
    let integral = Integral::new(image);
    points
        .iter()
        .map(|&(x, y)| {
            let (left, top) = (x as usize - 15 + 1, y as usize - 15 + 1);
            let mut words = [0u64; 4];
            for (i, &(x0, y0, x1, y1)) in pairs.iter().take(256).enumerate() {
                let a = integral.mean5(left + x0 as usize, top + y0 as usize);
                let b = integral.mean5(left + x1 as usize, top + y1 as usize);
                words[i / 64] |= u64::from(a < b) << (i % 64);
            }
            words
        })
        .collect()
}

/// Number of differing bits.
#[must_use]
pub fn hamming(a: &Descriptor, b: &Descriptor) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// For each descriptor of `query`, its nearest neighbour in `train` when within `max_distance` bits:
/// `(query index, train index, distance)`.
#[must_use]
pub fn match_nearest(
    query: &[Descriptor],
    train: &[Descriptor],
    max_distance: u32,
) -> Vec<(usize, usize, u32)> {
    query
        .iter()
        .enumerate()
        .filter_map(|(i, q)| {
            let (j, d) = train
                .iter()
                .enumerate()
                .map(|(j, t)| (j, hamming(q, t)))
                .min_by_key(|(_, d)| *d)?;
            (d <= max_distance).then_some((i, j, d))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::Luma;

    /// A flat grey picture with a ring of 16 pixels around `(10, 10)` set to `value` on the given indices.
    fn ring_picture(bright: impl Iterator<Item = usize>, value: u8) -> GrayImage {
        let mut image = GrayImage::from_pixel(21, 21, Luma([100]));
        for i in bright {
            image.put_pixel(
                (10 + RING[i].0) as u32,
                (10 + RING[i].1) as u32,
                Luma([value]),
            );
        }
        image
    }

    #[test]
    fn arcs_of_nine_are_found_even_when_they_wrap_around_the_ring() {
        let has_centre =
            |image: &GrayImage| fast9(image, 20).iter().any(|c| (c.x, c.y) == (10, 10));
        assert!(has_centre(&ring_picture(3..12, 200)));
        assert!(has_centre(&ring_picture((12..16).chain(0..5), 200)));
        assert!(has_centre(&ring_picture((8..16).chain(0..1), 200)));
        assert!(has_centre(&ring_picture(3..12, 20)), "dark arcs count too");
        assert!(!has_centre(&ring_picture(3..11, 200)), "eight is too few");
        assert!(
            !has_centre(&ring_picture((0..4).chain(8..12), 200)),
            "two runs of four are not one of nine"
        );
        assert!(!has_centre(&ring_picture(0..0, 200)));
        assert!(
            !has_centre(&ring_picture(3..12, 110)),
            "below the threshold"
        );
    }

    #[test]
    fn suppression_thins_clusters_and_strongest_orders_them() {
        let image = noise(64, 48, 9);
        let all = fast9(&image, 25);
        let thin = suppress_non_max(&all, 64, 48);
        assert!(!thin.is_empty() && thin.len() < all.len());
        let top = strongest(thin.clone(), 10);
        assert_eq!(top.len(), 10);
        assert!(top.windows(2).all(|w| w[0].score >= w[1].score));
        assert_eq!(strongest(thin.clone(), usize::MAX).len(), thin.len());
        let edge = [
            Corner {
                x: 0,
                y: 0,
                score: 5,
            },
            Corner {
                x: 1,
                y: 0,
                score: 5,
            },
        ];
        assert!(
            suppress_non_max(&edge, 4, 4).is_empty(),
            "equal neighbours go"
        );
    }

    #[test]
    fn strongest_breaks_ties_in_raster_order_across_orderings() {
        let corner = |x, y, score| Corner { x, y, score };
        let forward = vec![
            corner(5, 0, 10),
            corner(2, 1, 5),
            corner(0, 1, 5),
            corner(3, 1, 5),
            corner(1, 2, 5),
            corner(0, 2, 5),
            corner(4, 1, 5),
            corner(9, 9, 1),
        ];
        let mut reversed = forward.clone();
        reversed.reverse();
        let interleaved: Vec<Corner> = (0..forward.len())
            .map(|i| {
                forward[if i % 2 == 0 {
                    i / 2
                } else {
                    forward.len() - 1 - i / 2
                }]
            })
            .collect();
        let expected = vec![
            corner(5, 0, 10),
            corner(0, 1, 5),
            corner(2, 1, 5),
            corner(3, 1, 5),
        ];
        for (name, input) in [
            ("forward", forward),
            ("reversed", reversed),
            ("interleaved", interleaved),
        ] {
            assert_eq!(strongest(input, 4), expected, "{name}");
        }
    }

    fn pairs() -> Vec<Pair> {
        let mut s = 0x5EED_CAFE_u32;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 16) % 31
        };
        (0..256).map(|_| (next(), next(), next(), next())).collect()
    }

    #[test]
    fn descriptors_are_shift_stable_and_matching_recovers_the_shift() {
        let image = noise(120, 100, 4);
        let shifted = image::imageops::crop_imm(&image, 12, 7, 108, 93).to_image();
        let points: Vec<(u32, u32)> = vec![(40, 40), (70, 50), (90, 30)];
        let moved: Vec<(u32, u32)> = points.iter().map(|(x, y)| (x - 12, y - 7)).collect();
        let (a, b) = (
            brief(&image, &points, &pairs()),
            brief(&shifted, &moved, &pairs()),
        );
        assert!(a.iter().zip(&b).all(|(p, q)| hamming(p, q) == 0));
        let matches = match_nearest(&a, &b, 0);
        assert_eq!(matches, vec![(0, 0, 0), (1, 1, 0), (2, 2, 0)]);
        assert!(match_nearest(&a, &[], 10).is_empty());
        assert!(match_nearest(&a, &[[u64::MAX; 4]], 3).is_empty());
        assert!(
            brief(&image, &points, &pairs()[..8])
                .iter()
                .all(|d| d[1] == 0)
        );
    }

    #[test]
    fn a_box_cut_off_by_the_border_is_averaged_over_what_is_left() {
        let flat = GrayImage::from_pixel(40, 40, Luma([100]));
        let last = 40 - MARGIN - 1;
        assert_eq!(brief(&flat, &[(last, last)], &[(30, 30, 0, 0)]), [[0; 4]]);
    }
}
