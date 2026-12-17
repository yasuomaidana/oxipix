//! The circle transform of [`hough_circles`]: edge pixels vote along their gradient line, then each accumulator
//! peak gets the radius that most edge pixels agree on.
//!
//! The votes are counted band by band over the rows of the accumulator, so that with `parallel` every worker owns
//! its rows and nothing is merged; the counts do not depend on the bands. The radius of a peak only looks at the edge
//! pixels in the square around it, found through the row index of the raster-ordered edge list.

use super::super::canny::canny;
use crate::blur::gaussian_blur;
use crate::gradient::{sobel_x, sobel_y};
use crate::rows::for_each_band_from;
use image::GrayImage;

/// A circle found by [`hough_circles`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Circle {
    /// Centre column.
    pub x: f32,
    /// Centre row.
    pub y: f32,
    /// Radius in pixels.
    pub radius: f32,
}

/// Settings for [`hough_circles`].
#[derive(Clone, Copy, Debug)]
pub struct CircleParams {
    /// Smallest radius searched.
    pub min_radius: u32,
    /// Largest radius searched.
    pub max_radius: u32,
    /// Smallest distance between two centres.
    pub min_distance: f32,
    /// High Canny threshold (the low one is half of it).
    pub canny_high: f32,
    /// Votes a centre needs, and edge pixels a radius needs.
    pub votes: u32,
}

/// Accumulator cells (one per pixel) from which the rows are split over the worker threads.
const PARALLEL_FROM: usize = 1 << 18;
/// Pixels looked at together while looking for edge pixels.
const GROUP: usize = 16;
/// Below this a gradient component is too small for the votes to move across rows between two radii.
const FLAT: f32 = 0.05;

/// The edge pixels in raster order, with the unit gradient direction of each and the index of the first one of
/// every row (`first_in_row[h]` is the count).
struct Edges {
    points: Vec<(u32, u32)>,
    directions: Vec<(f32, f32)>,
    first_in_row: Vec<usize>,
}

impl Edges {
    fn new(image: &GrayImage, p: &CircleParams) -> Self {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let edges = canny(image, p.canny_high / 2.0, p.canny_high);
        // Directions from a smoothed copy: on a raw rasterised circle the 3x3 gradient angle is too coarse for the votes to meet.
        let smooth = gaussian_blur(image, 2.0);
        let (gx, gy) = (sobel_x(&smooth), sobel_y(&smooth));
        let mut found = Self {
            points: Vec::new(),
            directions: Vec::new(),
            first_in_row: Vec::with_capacity(h + 1),
        };
        for y in 0..h {
            found.first_in_row.push(found.points.len());
            let at = y * w;
            for (k, group) in edges.as_raw()[at..at + w].chunks(GROUP).enumerate() {
                // Most of an edge map is empty.
                if group.iter().fold(0, |any, &v| any | v) == 0 {
                    continue;
                }
                for (i, _) in group.iter().enumerate().filter(|(_, v)| **v != 0) {
                    let x = k * GROUP + i;
                    let (dx, dy) = (
                        f32::from(gx.as_raw()[at + x]),
                        f32::from(gy.as_raw()[at + x]),
                    );
                    // A zero gradient (which cannot happen on a Canny edge) would vote on the pixel itself.
                    let norm = dx.hypot(dy).max(f32::MIN_POSITIVE);
                    found.points.push((x as u32, y as u32));
                    found.directions.push((dx / norm, dy / norm));
                }
            }
        }
        found.first_in_row.push(found.points.len());
        found
    }

    /// The edge pixels of the rows `first..end` (clamped to the picture).
    fn rows(&self, first: usize, end: usize) -> std::ops::Range<usize> {
        let last = self.first_in_row.len() - 1;
        self.first_in_row[first.min(last)]..self.first_in_row[end.min(last)]
    }
}

/// Radii of one vote line `at + sign * r * direction` that can land in the rows `first..end` (the rounding is
/// left to the caller, so the range is widened by two radii).
fn radii_in_rows(
    (y, dy): (f32, f32),
    (first, end): (usize, usize),
    p: &CircleParams,
) -> std::ops::RangeInclusive<u32> {
    if dy.abs() < FLAT {
        return p.min_radius..=p.max_radius;
    }
    let (a, b) = ((first as f32 - 0.5 - y) / dy, (end as f32 - 0.5 - y) / dy);
    let (lo, hi) = (a.min(b) - 2.0, a.max(b) + 2.0);
    let (min, max) = (p.min_radius as f32, p.max_radius as f32);
    if hi < min || lo > max {
        return 1..=0;
    }
    (lo.max(min) as u32)..=(hi.min(max) as u32)
}

/// Adds the votes of the edge pixels that land in the rows of `band`, which starts at accumulator row `first`.
fn vote(band: &mut [u32], first: usize, edges: &Edges, size: (usize, usize), p: &CircleParams) {
    let (w, h) = size;
    let end = first + band.len() / w;
    let reach = p.max_radius as usize + 1;
    for i in edges.rows(first.saturating_sub(reach), end + reach) {
        let (x, y) = edges.points[i];
        let direction = edges.directions[i];
        for sign in [1.0f32, -1.0] {
            for r in radii_in_rows((y as f32, sign * direction.1), (first, end), p) {
                let cx = (x as f32 + sign * r as f32 * direction.0).round();
                let cy = (y as f32 + sign * r as f32 * direction.1).round();
                if cx >= 0.0
                    && cy >= first as f32
                    && (cx as usize) < w
                    && (cy as usize) < end.min(h)
                {
                    band[(cy as usize - first) * w + cx as usize] += 1;
                }
            }
        }
    }
}

/// The centre accumulator of the edge pixels.
fn accumulate(edges: &Edges, size: (usize, usize), p: &CircleParams) -> Vec<u32> {
    let (w, h) = size;
    let mut accumulator = vec![0u32; w * h];
    if w > 0 {
        for_each_band_from(PARALLEL_FROM, &mut accumulator, w, |first, band| {
            vote(band, first, edges, size, p);
        });
    }
    accumulator
}

/// Centre candidates: accumulator cells above `votes` that are local maxima, strongest first.
fn centres(accumulator: &[u32], w: usize, h: usize, votes: u32) -> Vec<(u32, usize, usize)> {
    let mut found = Vec::new();
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            let v = accumulator[i];
            if v > votes
                && v > accumulator[i - 1]
                && v >= accumulator[i + 1]
                && v > accumulator[i - w]
                && v >= accumulator[i + w]
            {
                found.push((v, x, y));
            }
        }
    }
    found.sort_by(|a, b| b.0.cmp(&a.0).then((a.2, a.1).cmp(&(b.2, b.1))));
    found
}

/// The radius with the most edge pixels (counting its two neighbouring integer radii) around `centre`.
fn best_radius(
    edges: &Edges,
    centre: (usize, usize),
    size: (usize, usize),
    p: &CircleParams,
) -> Option<(f32, u32)> {
    let mut bins = vec![0u32; p.max_radius as usize + 3];
    let reach = p.max_radius as usize + 1;
    let (left, right) = (
        centre.0.saturating_sub(reach) as u32,
        (centre.0 + reach) as u32,
    );
    for y in centre.1.saturating_sub(reach)..(centre.1 + reach + 1).min(size.1) {
        // The pixels of this row between the columns that can be in reach (they are sorted by column).
        let row = &edges.points[edges.first_in_row[y]..edges.first_in_row[y + 1]];
        let from = row.partition_point(|&(x, _)| x < left);
        let to = row.partition_point(|&(x, _)| x <= right);
        for &(x, y) in &row[from..to] {
            let d = ((x as f32 - centre.0 as f32).powi(2) + (y as f32 - centre.1 as f32).powi(2))
                .sqrt();
            if d >= p.min_radius as f32 - 1.0 && d <= p.max_radius as f32 + 1.0 {
                bins[(d.round() as usize).min(p.max_radius as usize + 2)] += 1;
            }
        }
    }
    (p.min_radius as usize..=p.max_radius as usize)
        .map(|r| (r, bins[r - 1] + bins[r] + bins[r + 1]))
        .max_by_key(|(r, count)| (*count, std::cmp::Reverse(*r)))
        .filter(|(_, count)| *count >= p.votes)
        .map(|(r, count)| (r as f32, count))
}

/// Circles of `image` by the gradient method; strongest centres first, no two closer than `min_distance`.
///
/// # Panics
///
/// Panics when `min_radius` is 0 or larger than `max_radius`.
#[must_use]
pub fn hough_circles(image: &GrayImage, p: &CircleParams) -> Vec<Circle> {
    assert!(
        p.min_radius > 0 && p.min_radius <= p.max_radius,
        "need 0 < min_radius <= max_radius"
    );
    let (w, h) = (image.width() as usize, image.height() as usize);
    let edges = Edges::new(image, p);
    let accumulator = accumulate(&edges, (w, h), p);
    let mut circles: Vec<Circle> = Vec::new();
    for (_, x, y) in centres(&accumulator, w, h, p.votes) {
        let apart = circles
            .iter()
            .all(|c| (c.x - x as f32).hypot(c.y - y as f32) >= p.min_distance);
        let radius = apart
            .then(|| best_radius(&edges, (x, y), (w, h), p))
            .flatten();
        circles.extend(radius.map(|(radius, _)| Circle {
            x: x as f32,
            y: y as f32,
            radius,
        }));
    }
    circles
}
