//! Smoothing, derivatives, morphology and pyramids on 8-bit images.

pub mod bilateral;
pub mod blur;
pub mod filter2d;
pub mod gradient;
pub mod median;
mod median3;
mod median5;
pub mod morph;
pub mod pyramid;
mod pyramid_up;
pub mod sharpen;
mod simd;
