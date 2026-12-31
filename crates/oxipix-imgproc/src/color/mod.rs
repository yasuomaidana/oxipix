//! Per-pixel arithmetic, thresholding, histogram equalisation (global and CLAHE), channel coverage and image quality
//! metrics.

pub mod arith;
#[cfg(target_arch = "aarch64")]
mod arith_neon;
pub mod clahe;
pub mod coverage;
pub mod equalize;
pub mod hash;
mod hsv;
mod lut;
pub mod quality;
pub mod threshold;
