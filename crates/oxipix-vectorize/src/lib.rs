//! Raster-to-vector extraction:
//! - Otsu automated binarization thresholding
//! - Moore-Neighbor 8-connected contour boundary tracing
//! - Ramer-Douglas-Peucker (RDP) polygonal simplification
//! - SVG `<path>` path synthesis

#![deny(missing_docs)]

// Compiles the examples of the README as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Contour tracing, simplification and SVG synthesis.
pub mod contour;

pub use contour::{
    SvgVectorPath, VectorizeConfig, VectorizedGraphic, otsu_threshold, perpendicular_distance,
    simplify_rdp, trace_moore_neighbor_contours, vectorize_rgba_to_svg,
};
