//! The per-pixel operations of a chain (weighted sum, scaling, equalisation) equal their CPU twins byte for byte.
#![cfg(feature = "imgproc")]

mod add_weighted;
mod convert_scale;
mod equalize;
