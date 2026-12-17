//! Operations that look at a neighbourhood of each pixel: smoothing (edge-preserving too), derivatives and
//! rectangular morphology.

pub(crate) mod bilateral;
pub(crate) mod filter2d;
pub(crate) mod gaussian;
pub(crate) mod laplacian;
pub(crate) mod morph;
