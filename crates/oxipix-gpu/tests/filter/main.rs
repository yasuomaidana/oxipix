//! The neighbourhood operations of a chain (Gaussian blur, Laplacian and rectangular morphology) equal their CPU
//! twins byte for byte.
#![cfg(feature = "imgproc")]

mod gaussian;
mod laplacian;
mod morph;
