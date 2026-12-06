//! Optional wgpu acceleration for document-sized RGBA images.
//!
//! [`GpuImageExt`] adds GPU-backed operations to [`image::ImageBuffer`]. Each one runs on
//! the shared [`GpuContext`] when an adapter exists and otherwise on the CPU reference in
//! [`cpu`], so callers never need to branch.

#![deny(missing_docs)]

// Compiles the examples of the README as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod context;
pub mod cpu;
mod ext;
pub mod shaders;

#[doc(hidden)]
pub use context::ChainOp;
pub use context::{GpuContext, GpuError};
#[doc(hidden)]
pub use ext::GAUSSIAN_3X3;
pub use ext::GpuImageExt;
