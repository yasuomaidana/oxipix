//! Axis-parameterized ZMAD strip overlap discovery and drift estimation by phase correlation.

#[cfg(feature = "fft")]
mod drift;
mod proof;
mod zmad;

use image::RgbaImage;
use std::ops::RangeInclusive;

#[cfg(feature = "fft")]
pub use drift::estimate_orthogonal_drift_ecc;
pub use proof::{OverlapRefusal, StripOverlap, find_strip_overlap};

/// Orientation axis for 2D overlap registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapAxis {
    /// Vertical strip sequence (top image overlapping bottom image).
    Vertical,
    /// Horizontal strip sequence (left image overlapping right image).
    Horizontal,
}

/// The overlaps between the given parts of the first strip's extent, and the common extent across the axis. `None` when
/// there is nothing to compare.
fn overlap_range(
    (img_a, img_b): (&RgbaImage, &RgbaImage),
    axis: OverlapAxis,
    (min_ratio, max_ratio): (f64, f64),
) -> Option<(RangeInclusive<u32>, u32)> {
    let along = |img: &RgbaImage| match axis {
        OverlapAxis::Vertical => img.dimensions(),
        OverlapAxis::Horizontal => (img.height(), img.width()),
    };
    let ((cross_a, extent_a), (cross_b, extent_b)) = (along(img_a), along(img_b));
    let least = least_overlap(extent_a, min_ratio);
    let most = ((f64::from(extent_a) * max_ratio) as u32)
        .min(extent_a.saturating_sub(1))
        .min(extent_b.saturating_sub(1));
    let cross = cross_a.min(cross_b);
    (most > least && cross > 0).then_some((least..=most, cross))
}

fn least_overlap(extent: u32, min_ratio: f64) -> u32 {
    ((f64::from(extent) * min_ratio) as u32).max(12)
}

/// Detects overlap extent between two consecutive image strips using Zero-Mean Absolute Difference (ZMAD).
///
/// It returns the overlap with the smallest error and never refuses. Two blank margins have no error at all, and strips
/// that do not belong together can have a small one: use [`find_strip_overlap`] to tell a join from a guess.
#[must_use]
pub fn detect_strip_overlap_zmad(
    img_a: &RgbaImage,
    img_b: &RgbaImage,
    axis: OverlapAxis,
    min_ratio: f64,
    max_ratio: f64,
) -> (u32, f64) {
    if let Some((overlaps, cross)) = overlap_range((img_a, img_b), axis, (min_ratio, max_ratio)) {
        return zmad::search((img_a, img_b), axis, overlaps, cross);
    }
    let extent = match axis {
        OverlapAxis::Vertical => img_a.height(),
        OverlapAxis::Horizontal => img_a.width(),
    };
    (least_overlap(extent, min_ratio), f64::MAX)
}
