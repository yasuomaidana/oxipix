//! Operations of a [`GpuChain`](super::GpuChain) that live in modules of their own.

#[cfg(feature = "imgproc")]
pub(crate) mod canny;
#[cfg(feature = "imgproc")]
pub(crate) mod convert_scale;
#[cfg(feature = "imgproc")]
pub(crate) mod filter2d;
#[cfg(feature = "imgproc")]
pub(crate) mod gaussian;
#[cfg(feature = "imgproc")]
pub(crate) mod hough;
#[cfg(feature = "imgproc")]
pub(crate) mod laplacian;
