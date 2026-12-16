//! Operations of a [`GpuChain`](super::GpuChain) that live in modules of their own.

#[cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]
pub(crate) mod add_weighted;
#[cfg(feature = "imgproc")]
pub(crate) mod canny;
#[cfg(feature = "imgproc")]
pub(crate) mod convert_scale;
#[cfg(feature = "imgproc")]
pub(crate) mod gaussian;
#[cfg(feature = "imgproc")]
pub(crate) mod hough;
#[cfg(feature = "imgproc")]
pub(crate) mod laplacian;
#[cfg(feature = "imgproc")]
pub(crate) mod morph;
#[cfg(feature = "imgproc")]
mod warp_affine;
#[cfg(feature = "imgproc")]
mod warp_perspective;
#[cfg(feature = "imgproc")]
pub use warp_affine::WarpAffine;
#[cfg(feature = "imgproc")]
pub use warp_perspective::WarpHomography;
