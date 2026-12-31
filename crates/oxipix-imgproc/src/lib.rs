//! OpenCV-style image processing kernels on 8-bit images, written so the compiler can vectorise them.
//!
//! The functions work on whole rows of bytes (no per-pixel `Pixel` accessors, no bounds-checked
//! neighbourhood lookups) and return the same results as the equivalent `imageproc` functions, which the
//! tests check. See the `PERF_QUEUE.md` of the `rust-cv-guide` repository for the measured speed-ups.
//!
//! Modules are grouped by topic (`filter`, `detect`, `geometry`, `color`) and re-exported here, so every
//! kernel is reachable as `oxipix::imgproc::<name>` through the `oxipix` facade, or `oxipix_imgproc::<name>`.

#![deny(missing_docs)]
#![deny(unsafe_op_in_unsafe_fn)]

// Compiles the examples of the README as doctests; one of them matches a template.
#[cfg(all(doctest, feature = "fft"))]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

#[macro_use]
#[path = "generated/median_networks.rs"]
mod median_networks;

mod bands;
#[cfg(feature = "fft")]
pub(crate) mod fft;
pub(crate) use oxipix_core::rows;
#[cfg(test)]
pub(crate) use oxipix_core::testing;

#[cfg(test)]
mod parallel_tests;

pub mod color;
pub mod detect;
pub mod filter;
pub mod geometry;

pub use color::{arith, clahe, coverage, equalize, hash, quality, threshold};
pub use detect::{canny, components, contours, features, hough, orb, template, thin};
pub use filter::{bilateral, blur, filter2d, gradient, median, morph, pyramid, sharpen};
#[cfg(feature = "fft")]
pub use geometry::phase;
pub use geometry::{distance, resize, undistort, warp};
