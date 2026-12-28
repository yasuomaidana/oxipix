//! WGSL compute shaders for 3x3 convolution, perspective rectification, lens undistortion and exact resize.
//!
//! Shader sources live in `shaders/*.wgsl` and are embedded at compile time. Their buffer
//! bindings and uniform layouts must stay in sync with the dispatch code in `context`.

/// WGSL compute shader for 3x3 spatial convolution. Edges are clamped and alpha is preserved.
pub const CONVOLUTION_2D_WGSL: &str = include_str!("shaders/convolution_2d.wgsl");

/// WGSL compute shader for perspective rectification with bilinear sampling and a white background.
pub const PERSPECTIVE_WARP_WGSL: &str = include_str!("shaders/perspective_warp.wgsl");

/// WGSL compute shader for bilinear affine warps with a black background, equal to the CPU bit for bit.
pub const WARP_AFFINE_WGSL: &str = concat!(
    include_str!("shaders/geometry/warp_affine.wgsl"),
    include_str!("shaders/geometry/bilinear.wgsl"),
);

/// Bilinear remap by a map of source positions.
pub const REMAP_WGSL: &str = concat!(
    include_str!("shaders/geometry/remap.wgsl"),
    include_str!("shaders/geometry/bilinear.wgsl"),
);

/// WGSL compute shader for bilinear perspective warps with a black background, equal to the CPU bit for bit.
pub const WARP_HOMOGRAPHY_WGSL: &str = include_str!("shaders/geometry/warp_perspective.wgsl");

/// WGSL compute shader for lens distortion removal (OpenCV model: radial `k1 k2 k3`, tangential `p1 p2`).
/// Bilinear samples; positions outside the source give transparent black, like the CPU `undistort`.
pub const UNDISTORT_WGSL: &str = include_str!("shaders/undistort.wgsl");

/// WGSL compute shader for the FAST strengths of ORB.
pub const ORB_SCORE_WGSL: &str = include_str!("shaders/orb_score.wgsl");

/// WGSL compute shader for ORB's non-maximum suppression and integer sums.
pub const ORB_CORNERS_WGSL: &str = include_str!("shaders/orb_corners.wgsl");

/// WGSL compute shader for ORB's rotated BRIEF, equal to the CPU bit for bit.
pub const ORB_BRIEF_WGSL: &str = include_str!("shaders/orb_brief.wgsl");

/// WGSL compute shader for the column pass of the exact Euclidean distance transform.
pub const DISTANCE_COLUMNS_WGSL: &str = include_str!("shaders/distance/columns.wgsl");

/// WGSL compute shader for the row pass of the exact Euclidean distance transform.
pub const DISTANCE_ROWS_WGSL: &str = include_str!("shaders/distance/rows.wgsl");

/// WGSL compute shader for the 3x3 median of grey or RGBA pictures.
pub const MEDIAN_3X3_WGSL: &str = include_str!("shaders/filter/median3.wgsl");

/// WGSL compute shader for the 5x5 median of grey or RGBA pictures.
pub const MEDIAN_5X5_WGSL: &str = include_str!("shaders/filter/median5.wgsl");

/// WGSL compute shader for `INTER_LINEAR_EXACT` of packed grey pictures, with taps computed on the CPU.
pub const RESIZE_EXACT_WGSL: &str = include_str!("shaders/resize_exact.wgsl");

/// WGSL compute shader for `alpha * x + beta` on every byte, through a table computed on the CPU.
pub const CONVERT_SCALE_WGSL: &str = include_str!("shaders/arith/convert_scale.wgsl");

/// WGSL compute shader for `alpha * x + beta * y + gamma` on every byte of two pictures, through a table computed on
/// the CPU.
pub const ADD_WEIGHTED_WGSL: &str = include_str!("shaders/arith/add_weighted.wgsl");
/// WGSL compute shader for rectangular erosion and dilation of packed grey pictures.
pub const RECT_MORPH_WGSL: &str = include_str!("shaders/morph/rect.wgsl");

/// WGSL compute shader for the saturating difference of two packed grey pictures, the last pass of the hats.
pub const SUBTRACT_WGSL: &str = include_str!("shaders/morph/subtract.wgsl");

/// WGSL compute shader for the HSV range test of RGBA pictures, equal to the CPU on every byte.
pub const IN_RANGE_HSV_WGSL: &str = include_str!("shaders/color/in_range_hsv.wgsl");

/// WGSL compute shader for the bilateral filter of packed grey or RGBA pictures, with the weight tables
/// computed on the CPU.
pub const BILATERAL_WGSL: &str = include_str!("shaders/filter/bilateral.wgsl");
