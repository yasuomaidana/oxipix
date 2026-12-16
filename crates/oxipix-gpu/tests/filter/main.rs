//! The neighbourhood operations of a chain (Gaussian blur, Laplacian and rectangular morphology) equal their CPU
//! twins byte for byte; the bilateral filter is within one of its twin.
#![cfg(feature = "imgproc")]

mod bilateral;
mod gaussian;
mod laplacian;
mod morph;
