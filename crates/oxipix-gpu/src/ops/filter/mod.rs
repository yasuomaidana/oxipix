//! Operations that look at a neighbourhood of each pixel: smoothing (edge-preserving too), correlation,
//! derivatives and rectangular morphology.

pub(crate) mod bilateral;
pub(crate) mod filter2d;
pub(crate) mod gaussian;
pub(crate) mod laplacian;
pub(crate) mod morph;
