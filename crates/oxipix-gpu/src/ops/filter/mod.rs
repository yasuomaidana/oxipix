//! Operations that look at a neighbourhood of each pixel: smoothing (edge-preserving too), derivatives,
//! rectangular morphology the pyramid step down
//! and linear resizing.

pub(crate) mod bilateral;
pub(crate) mod filter2d;
pub(crate) mod gaussian;
pub(crate) mod laplacian;
pub(crate) mod morph;
pub(crate) mod pyr_down;
pub(crate) mod resize;
pub(crate) mod sobel;
