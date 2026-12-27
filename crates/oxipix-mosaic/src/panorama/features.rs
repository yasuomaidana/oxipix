//! What a frame is recognised by: ORB keypoints of a reduced copy, spread over the whole frame.

use super::homography::{Match, distance};
use super::survey::noise_variance;
use image::{GrayImage, RgbaImage};
use oxipix_core::luma::rgba_to_luma_vec;
use oxipix_imgproc::features::{Descriptor, MARGIN, hamming};
use oxipix_imgproc::orb::{KeyPoint, OrbParams, orb_compute, orb_detect};
use oxipix_imgproc::pyramid::pyr_down;
use std::collections::BTreeMap;

/// Most pixels of the picture the corners are taken from. A larger frame is halved until it fits: in a photo of a
/// page at full resolution the patch of a corner holds a single letter, and the page is full of the same letters.
const WORKING_PIXELS: u32 = 1600 * 1200;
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
    /// Pixels of the frame per pixel of `picture`.
    pub(super) shrink: f64,
    /// Variance of the noise of `picture`.
    pub(super) noise: f32,
    pub(super) points: Vec<(f64, f64)>,
    pub(super) descriptors: Vec<Descriptor>,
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
        let mut picture =
            GrayImage::from_raw(w, h, rgba_to_luma_vec(frame)).expect("one luma value per pixel");
        let mut shrink = 1.0;
        while picture.width() * picture.height() > WORKING_PIXELS {
            picture = pyr_down(&picture);
            shrink *= 2.0;
        }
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
            picture,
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
