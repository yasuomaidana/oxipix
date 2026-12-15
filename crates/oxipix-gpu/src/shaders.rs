//! WGSL compute shaders for 3x3 convolution, perspective rectification, lens undistortion and exact resize.
//!
//! Shader sources live in `shaders/*.wgsl` and are embedded at compile time. Their buffer
//! bindings and uniform layouts must stay in sync with the dispatch code in `context`.

/// WGSL compute shader for 3x3 spatial convolution. Edges are clamped and alpha is preserved.
pub const CONVOLUTION_2D_WGSL: &str = include_str!("shaders/convolution_2d.wgsl");

/// WGSL compute shader for perspective rectification with bilinear sampling and a white background.
pub const PERSPECTIVE_WARP_WGSL: &str = include_str!("shaders/perspective_warp.wgsl");

/// WGSL compute shader for lens distortion removal (OpenCV model: radial `k1 k2 k3`, tangential `p1 p2`).
/// Bilinear samples; positions outside the source give transparent black, like the CPU `undistort`.
pub const UNDISTORT_WGSL: &str = include_str!("shaders/undistort.wgsl");

/// WGSL compute shader for `INTER_LINEAR_EXACT` of packed grey pictures, with taps computed on the CPU.
pub const RESIZE_EXACT_WGSL: &str = include_str!("shaders/resize_exact.wgsl");
