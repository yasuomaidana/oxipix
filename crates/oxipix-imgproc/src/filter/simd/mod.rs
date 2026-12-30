//! Explicit SIMD kernels (ADR-0006, rung 3). The only place in this crate's filters with `unsafe` code.
//!
//! Each kernel has a safe API, does a prefix of the work and leaves the rest to the scalar code, which is
//! also the whole implementation on other architectures.

#![deny(unsafe_op_in_unsafe_fn)]

pub(super) mod gradient;
pub(super) mod morph;
pub(super) mod pyramid;
pub(super) mod pyramid_up;
mod taps;
mod window;

pub(super) use taps::{Lanes, MAX_PAIRS, Weights};
#[cfg(test)]
pub(super) use window::wide_rows_versions;
pub(super) use window::{fill_wide_rows, fill_window_rows};

#[cfg(target_arch = "x86_64")]
mod avx2;
