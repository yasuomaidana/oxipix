//! Optional wgpu acceleration for document-sized RGBA images.
//!
//! [`GpuImageExt`] adds GPU-backed operations to [`image::ImageBuffer`]. Each one runs on
//! the shared [`GpuContext`] when an adapter exists and otherwise on the CPU reference in
//! [`cpu`], so callers never need to branch.
//!
//! [`GpuImage`] is the resident form: it keeps a picture in a GPU buffer between operations. On `wasm32`,
//! create the context with [`GpuContext::new_async`] and read back with [`GpuImage::download_async`];
//! [`GpuImageExt`] runs on the CPU there.

#![deny(missing_docs)]
// wgpu handles are `!Send` in the browser; the same `Arc` is shared between threads on native targets.
#![cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]

// Compiles the examples of the README as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

mod context;
pub mod cpu;
mod ext;
mod pool;
mod resident;
mod run;
pub mod shaders;

#[doc(hidden)]
pub use context::ChainOp;
pub use context::{GpuContext, GpuError};
#[doc(hidden)]
pub use ext::GAUSSIAN_3X3;
pub use ext::GpuImageExt;
pub use pool::PoolStats;
pub use resident::{GpuChannels, GpuImage, GpuPixel};
