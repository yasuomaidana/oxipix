//! Optional wgpu acceleration for document-sized RGBA images.
//!
//! [`GpuImageExt`] adds GPU-backed operations to [`image::ImageBuffer`]. Each one runs on
//! the shared [`GpuContext`] when an adapter exists and otherwise on the CPU reference in
//! [`cpu`], so callers never need to branch.
//!
//! [`GpuImage`] is the resident form: it keeps a picture in a GPU buffer between operations, and
//! [`GpuContext::chain`] runs several [`GpuOp`]s on it in one submission. Each operation has a CPU twin,
//! [`GpuOp::run_cpu`]. On `wasm32`,
//! create the context with [`GpuContext::new_async`] and read back with [`GpuImage::download_async`];
//! [`GpuImageExt`] runs on the CPU there.

#![deny(missing_docs)]
// wgpu handles are `!Send` in the browser; the same `Arc` is shared between threads on native targets.
#![cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]

// Compiles the examples of the README as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod chain;
mod context;
pub mod cpu;
mod ext;
mod op;
mod ops;
#[cfg(feature = "imgproc")]
pub mod orb;
mod pool;
mod resident;
mod run;
pub mod shaders;

pub use chain::GpuChain;
pub use context::{GpuContext, GpuError};
#[doc(hidden)]
pub use ext::GAUSSIAN_3X3;
pub use ext::GpuImageExt;
#[cfg(feature = "imgproc")]
pub use op::ResizeExact;
#[cfg(feature = "imgproc")]
pub use op::Undistort;
pub use op::{Convolve3x3, GpuOp, WarpPerspective};
#[cfg(feature = "imgproc")]
pub use ops::InRangeHsv;
#[cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]
pub use ops::add_weighted::AddWeighted;
#[cfg(feature = "imgproc")]
pub use ops::bilateral::Bilateral;
#[cfg(feature = "imgproc")]
pub use ops::canny::Canny;
#[cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]
pub use ops::circles::hough_circles;
#[cfg(feature = "imgproc")]
pub use ops::circles::hough_circles_async;
#[cfg(feature = "imgproc")]
pub use ops::clahe::Clahe;
#[cfg(feature = "imgproc")]
pub use ops::convert_scale::ConvertScale;
#[cfg(feature = "imgproc")]
pub use ops::distance::{DistanceColumns, DistanceRows, distance_values};
#[cfg(feature = "imgproc")]
pub use ops::equalize::EqualizeHist;
#[cfg(feature = "imgproc")]
pub use ops::filter2d::Filter2d;
#[cfg(feature = "imgproc")]
pub use ops::gaussian::GaussianBlur;
#[cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]
pub use ops::hough::hough_lines;
#[cfg(feature = "imgproc")]
pub use ops::hough::hough_lines_async;
#[cfg(feature = "imgproc")]
pub use ops::laplacian::Laplacian;
#[cfg(feature = "imgproc")]
pub use ops::median::{MedianBlur3x3, MedianBlur5x5};
#[cfg(feature = "imgproc")]
pub use ops::morph::{BlackHat, Dilate, Erode, Gradient, TopHat};
#[cfg(feature = "imgproc")]
pub use ops::pyr_down::PyrDown;
#[cfg(feature = "imgproc")]
pub use ops::resize::Resize;
#[cfg(feature = "imgproc")]
pub use ops::sobel::Sobel;
#[cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]
pub use ops::ssim::ssim;
#[cfg(feature = "imgproc")]
pub use ops::ssim::ssim_async;
#[cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]
pub use ops::template::match_template;
#[cfg(feature = "imgproc")]
pub use ops::template::match_template_async;
#[cfg(feature = "imgproc")]
pub use ops::threshold::Threshold;
#[cfg(feature = "imgproc")]
pub use ops::{Remap, WarpAffine, WarpHomography};
pub use pool::PoolStats;
pub use resident::{GpuChannels, GpuImage, GpuPixel};
