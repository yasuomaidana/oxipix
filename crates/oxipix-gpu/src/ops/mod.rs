//! Operations of a [`GpuChain`](super::GpuChain) that live in modules of their own.

#[cfg(feature = "imgproc")]
pub(crate) mod canny;
#[cfg(feature = "imgproc")]
pub(crate) mod gaussian;
#[cfg(feature = "imgproc")]
pub(crate) mod hough;
#[cfg(feature = "imgproc")]
pub(crate) mod laplacian;
#[cfg(feature = "imgproc")]
pub(crate) mod threshold;
