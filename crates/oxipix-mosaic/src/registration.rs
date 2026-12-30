//! Axis-parameterized ZMAD strip overlap discovery and drift estimation by phase correlation.

#[cfg(feature = "fft")]
mod drift;
mod zmad;

use image::RgbaImage;

#[cfg(feature = "fft")]
pub use drift::estimate_orthogonal_drift_ecc;

/// Orientation axis for 2D overlap registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapAxis {
    /// Vertical strip sequence (top image overlapping bottom image).
    Vertical,
    /// Horizontal strip sequence (left image overlapping right image).
    Horizontal,
}

/// Detects overlap extent between two consecutive image strips using Zero-Mean Absolute Difference (ZMAD).
#[must_use]
pub fn detect_strip_overlap_zmad(
    img_a: &RgbaImage,
    img_b: &RgbaImage,
    axis: OverlapAxis,
    min_ratio: f64,
    max_ratio: f64,
) -> (u32, f64) {
    let (extent_a, extent_b, cross_dim) = match axis {
        OverlapAxis::Vertical => (
            img_a.height(),
            img_b.height(),
            img_a.width().min(img_b.width()),
        ),
        OverlapAxis::Horizontal => (
            img_a.width(),
            img_b.width(),
            img_a.height().min(img_b.height()),
        ),
    };

    let min_overlap = ((extent_a as f64 * min_ratio) as u32).max(12);
    let max_overlap = ((extent_a as f64 * max_ratio) as u32)
        .min(extent_a.saturating_sub(1))
        .min(extent_b.saturating_sub(1));

    if max_overlap <= min_overlap || cross_dim == 0 {
        return (min_overlap, f64::MAX);
    }

    zmad::search((img_a, img_b), axis, min_overlap..=max_overlap, cross_dim)
}
