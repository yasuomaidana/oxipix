//! What a frame is recognised by: ORB keypoints of a reduced copy, spread over the whole frame.

use super::blotches::Blotches;
use super::homography::{Match, distance};
use super::survey::noise_variance;
use image::{GrayImage, RgbaImage};
use oxipix_core::luma::rgba_to_luma_vec;
use oxipix_imgproc::blur::gaussian_blur;
use oxipix_imgproc::features::{Descriptor, MARGIN, hamming};
use oxipix_imgproc::orb::{KeyPoint, OrbParams, orb_compute, orb_detect};
use oxipix_imgproc::pyramid::pyr_down;
use oxipix_imgproc::warp::warp_perspective;
use std::collections::BTreeMap;

/// Pixels up to which a frame is compared as it is. At full resolution the patch of a corner holds a single letter, and
/// the page is full of the same letters.
const LARGE: u32 = 3200 * 2400;
/// Pixels that a larger frame keeps at least. With fewer a changed amount is not seen any more, and with more the noise
/// is not averaged away.
const DETAIL: u32 = 2000 * 1500;
/// Each level of the pyramid is divided into this many cells across and down ...
const CELLS: f32 = 8.0;
/// ... and gives this many corners per cell, so that a badly lit part of the frame has as many as a bright one.
const PER_CELL: usize = 10;
/// Hamming distance (of 256 bits) above which two descriptors do not match.
const MAX_DISTANCE: u32 = 64;
/// A match counts only when its distance is at most 85 % of that of the best look-alike elsewhere, so letters that
/// occur more than once drop out.
const DISTINCT: (u32, u32) = (100, 85);
/// Corners closer than this are the same corner on two levels of the pyramid.
const SAME_CORNER: f64 = 8.0;

/// A frame reduced to its working size, with its keypoints. All positions are in pixels of that size.
pub(super) struct Frame {
    pub(super) picture: GrayImage,
    /// The frame before it was reduced.
    pub(super) taken: GrayImage,
    /// Pixels of the frame per pixel of `picture`.
    pub(super) shrink: f64,
    /// The variance of the noise of `picture`.
    pub(super) noise: f32,
    pub(super) blotches: Blotches,
    pub(super) points: Vec<(f64, f64)>,
    pub(super) descriptors: Vec<Descriptor>,
}

/// `picture` with `DETAIL` pixels or more, but not many more, and how many of its pixels make one of those.
fn reduced(taken: &GrayImage) -> (GrayImage, f64) {
    let mut picture = taken.clone();
    let pixels = |p: &GrayImage| p.width() * p.height();
    let mut shrink = 1.0;
    while pixels(&picture) / 4 >= DETAIL {
        picture = pyr_down(&picture);
        shrink *= 2.0;
    }
    if pixels(&picture) < LARGE {
        return (picture, shrink);
    }
    // Halving once more would leave too little. Smoothed first, or thin strokes would be lost between the pixels read.
    let rest = (f64::from(pixels(&picture)) / f64::from(DETAIL)).sqrt();
    let smooth = gaussian_blur(&picture, 0.5 * (rest * rest - 1.0).sqrt() as f32);
    let side = |v: u32| (f64::from(v) / rest) as u32;
    let size = (side(smooth.width()), side(smooth.height()));
    let r = rest as f32;
    let map = [r, 0.0, 0.0, 0.0, r, 0.0, 0.0, 0.0, 1.0];
    (warp_perspective(&smooth, &map, size), shrink * rest)
}

/// The strongest corners of every cell of every pyramid level.
fn spread(found: Vec<KeyPoint>, (w, h): (u32, u32)) -> Vec<KeyPoint> {
    let cell = |at: f32, side: u32| (at * CELLS / side as f32) as u32;
    let mut cells: BTreeMap<_, Vec<KeyPoint>> = BTreeMap::new();
    for k in found {
        let key = (k.octave, cell(k.y, h), cell(k.x, w));
        cells.entry(key).or_default().push(k);
    }
    cells
        .into_values()
        .flat_map(|mut cell| {
            cell.sort_by(|a, b| b.response.total_cmp(&a.response));
            cell.truncate(PER_CELL);
            cell
        })
        .collect()
}

impl Frame {
    pub(super) fn new(frame: &RgbaImage) -> Self {
        let (w, h) = frame.dimensions();
        let taken =
            GrayImage::from_raw(w, h, rgba_to_luma_vec(frame)).expect("one luma value per pixel");
        let (picture, shrink) = reduced(&taken);
        let params = OrbParams {
            // Every corner: `spread` chooses.
            n_features: 1 << 20,
            edge_threshold: MARGIN,
            ..OrbParams::default()
        };
        let found = orb_detect(&picture, &params).expect("valid ORB parameters");
        let mut kept = spread(found, picture.dimensions());
        let descriptors = orb_compute(&picture, &mut kept, &params).expect("valid ORB parameters");
        Self {
            points: kept
                .iter()
                .map(|k| (f64::from(k.x), f64::from(k.y)))
                .collect(),
            noise: noise_variance(&picture),
            blotches: Blotches::new(&picture),
            picture,
            taken,
            shrink,
            descriptors,
        }
    }

    /// The distance of every keypoint from `descriptor`.
    fn distances(&self, descriptor: &Descriptor) -> Vec<u32> {
        let own = self.descriptors.iter();
        own.map(|d| hamming(d, descriptor)).collect()
    }

    /// The keypoint most like `descriptor`, when it is near and nothing elsewhere in the frame is nearly as like.
    fn distinct(&self, descriptor: &Descriptor) -> Option<usize> {
        let distances = self.distances(descriptor);
        let (best, d) = nearest(&distances)?;
        let place = self.points[best];
        let mut near_rivals = distances
            .iter()
            .zip(&self.points)
            .filter(|(rival, _)| d * DISTINCT.0 > **rival * DISTINCT.1);
        let alone = near_rivals.all(|(_, p)| distance(*p, place) <= SAME_CORNER);
        (d <= MAX_DISTANCE && alone).then_some(best)
    }
}

/// The first of the smallest distances and its index.
fn nearest(distances: &[u32]) -> Option<(usize, u32)> {
    distances
        .iter()
        .copied()
        .enumerate()
        .min_by_key(|(_, d)| *d)
}

/// Distinct matches that are each other's nearest neighbour.
pub(super) fn matches(earlier: &Frame, later: &Frame) -> Vec<Match> {
    later
        .descriptors
        .iter()
        .zip(&later.points)
        .filter_map(|(descriptor, from)| {
            let there = earlier.distinct(descriptor)?;
            let (back, _) = nearest(&later.distances(&earlier.descriptors[there]))?;
            (distance(later.points[back], *from) < SAME_CORNER)
                .then_some((*from, earlier.points[there]))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Else strokes thinner than the distance between the pixels read come and go.
    #[test]
    fn a_pattern_finer_than_the_reduced_pixels_becomes_an_even_grey() {
        let fine = GrayImage::from_fn(2800, 2800, |x, y| image::Luma([(x + y) as u8 % 2 * 200]));
        let (picture, shrink) = reduced(&fine);
        assert!(shrink > 1.5 && shrink < 2.0, "{shrink}");
        let inner = |x: &u32| (10..picture.width() - 10).contains(x);
        let levels = picture
            .enumerate_pixels()
            .filter(|(x, y, _)| inner(x) && inner(y));
        let levels: Vec<u8> = levels.map(|(_, _, p)| p.0[0]).collect();
        let (least, most) = (levels.iter().min().unwrap(), levels.iter().max().unwrap());
        assert!(most - least < 20, "{least} to {most}");
    }
}
