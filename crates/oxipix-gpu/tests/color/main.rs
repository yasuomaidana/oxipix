//! The per-pixel operations of a chain (weighted sum, scaling, equalisation, CLAHE, thresholding, the HSV range test) equal their CPU twins byte for byte.
#![cfg(feature = "imgproc")]

mod add_weighted;
mod clahe;
mod convert_scale;
mod equalize;
mod in_range_hsv;
mod threshold;
