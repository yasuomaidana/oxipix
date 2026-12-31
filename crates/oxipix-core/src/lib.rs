//! Building blocks shared by the `oxipix` crates: BT.601 luminance and the row bands behind `parallel`, and the pixel
//! density recorded in image files.
//!
//! Applications should depend on `oxipix` (or on one of the module crates) instead of on this crate.

#![deny(missing_docs)]

// Compiles the examples of the README as doctests.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

pub mod density;
pub mod luma;
/// RGBA pixels as byte planes. Internal to the `oxipix` crates: no stability promise.
#[doc(hidden)]
pub mod pixels;
/// Row-level helpers shared by the kernels. Internal to the `oxipix` crates: no stability promise.
#[doc(hidden)]
pub mod rows;
/// Fixtures and overrides for the tests of the `oxipix` crates (feature `test-hooks`).
#[cfg(any(test, feature = "test-hooks"))]
#[doc(hidden)]
pub mod testing;
