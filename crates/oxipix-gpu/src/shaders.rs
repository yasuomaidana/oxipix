//! WGSL compute shaders for 3x3 convolution and perspective rectification.

/// WGSL compute shader for arbitrary 3x3 2D spatial convolution (Gaussian, Sobel, Laplacian, Sharpen).
pub const CONVOLUTION_2D_WGSL: &str = include_str!("shaders/convolution_2d.wgsl");

/// WGSL compute shader for matrix perspective transformation (homography rectification for barcodes).
pub const PERSPECTIVE_WARP_WGSL: &str = include_str!("shaders/perspective_warp.wgsl");

/// WGSL compute shader for lens distortion removal (OpenCV model: radial `k1 k2 k3`, tangential `p1 p2`).
/// Bilinear samples; positions outside the source give transparent black, like the CPU `undistort`.
pub const UNDISTORT_WGSL: &str = include_str!("shaders/undistort.wgsl");
