//! 2D image registration, strip overlap discovery, perspective homography unwarping and
//! multi-frame mosaic stitching, all on top of [`oxipix_imgproc`].

#![deny(missing_docs)]

// Compiles the examples of the README as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Error type for mosaic operations.
pub mod error;
/// Luminance and per-channel helpers.
pub mod luma;
/// Panorama stitching with feature matching.
pub mod panorama;
/// Quadrilateral unwarping and dominant-quad dewarp.
pub mod perspective;
/// Strip overlap detection and drift estimation.
pub mod registration;
mod simd;
/// Pairwise and multi-frame stitching.
pub mod stitch;

pub use error::MosaicError;
pub use luma::{
    map_rgb_channels, map_rgb_planes, map_rgba_channels, rgb_to_luma_u8, rgba_to_luma_vec,
};
pub use panorama::{PanoramaError, stitch_panorama, try_stitch_panorama};
pub use perspective::{auto_dewarp_dominant_quad, unwarp_quad_rgba};
#[cfg(feature = "fft")]
pub use registration::estimate_orthogonal_drift_ecc;
pub use registration::{
    OverlapAxis, OverlapRefusal, StripOverlap, detect_strip_overlap_zmad, find_strip_overlap,
};
pub use stitch::{stitch_frames_feathered, stitch_pair_horizontal, stitch_pair_vertical};
