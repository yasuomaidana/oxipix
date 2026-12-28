//! Raster-to-vector extraction:
//! - Otsu automated binarization thresholding
//! - Outlines of 8-connected shapes and their holes, those of OpenCV's `findContours`
//! - Polygons of closed contours, those of OpenCV's `approxPolyDP`, and Ramer-Douglas-Peucker (RDP) for open lines
//! - SVG `<path>` path synthesis

#![deny(missing_docs)]

// Compiles the examples of the README as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

/// Contour tracing, simplification and SVG synthesis.
pub mod contour;
/// Simplification of closed contours, as OpenCV's `approxPolyDP`.
pub mod polygon;

pub use contour::{
    SvgVectorPath, VectorizeConfig, VectorizedGraphic, otsu_threshold, perpendicular_distance,
    simplify_rdp, trace_moore_neighbor_contours, vectorize_rgba_to_svg,
};
pub use polygon::approx_closed_polygon;
