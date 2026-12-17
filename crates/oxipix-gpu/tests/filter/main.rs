//! The neighbourhood operations of a chain (Gaussian blur, `filter2d`, Laplacian and rectangular morphology) equal
//! their CPU twins byte for byte.
#![cfg(feature = "imgproc")]

mod filter2d;
mod gaussian;
mod laplacian;
mod morph;
