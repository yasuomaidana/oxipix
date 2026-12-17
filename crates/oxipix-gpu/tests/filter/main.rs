//! The neighbourhood operations of a chain (Gaussian blur, `filter2d`, Laplacian, rectangular morphology and
//! `pyrDown`, and the linear resize) equal their CPU twins byte for byte; the bilateral filter is within one of its twin.
#![cfg(feature = "imgproc")]

mod bilateral;
mod filter2d;
mod gaussian;
mod laplacian;
mod morph;
mod pyr_down;
mod resize;
