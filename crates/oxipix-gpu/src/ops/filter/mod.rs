//! Operations that look at a neighbourhood of each pixel: smoothing (edge-preserving too), correlation,
//! derivatives, rectangular morphology, the pyramid's blur-and-halve and the linear resize.

pub(crate) mod bilateral;
pub(crate) mod filter2d;
pub(crate) mod gaussian;
pub(crate) mod laplacian;
pub(crate) mod morph;
pub(crate) mod pyr_down;
pub(crate) mod resize;
