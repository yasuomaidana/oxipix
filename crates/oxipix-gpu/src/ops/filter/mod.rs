//! Operations that look at a neighbourhood of each pixel: smoothing (edge-preserving too), derivatives,
//! rectangular morphology and the pyramid step down.

pub(crate) mod bilateral;
pub(crate) mod filter2d;
pub(crate) mod gaussian;
pub(crate) mod laplacian;
pub(crate) mod morph;
pub(crate) mod pyr_down;
