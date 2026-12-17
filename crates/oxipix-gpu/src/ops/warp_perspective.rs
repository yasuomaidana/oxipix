//! Perspective warp on a resident picture, equal to [`oxipix_imgproc::geometry::warp::warp_perspective`].

/// Bilinear perspective warp into a `width` x `height` picture; positions outside the source are black
/// (transparent). RGBA only. CPU twin: [`oxipix_imgproc::geometry::warp::warp_perspective`], which it equals on
/// every byte. [`WarpPerspective`](crate::WarpPerspective) is the older operation that paints outside positions
/// white and blends in `f32`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpHomography {
    /// Row-major 3x3 matrix taking destination `(x, y)` to the source position
    /// `((m0 x + m1 y + m2) / w, (m3 x + m4 y + m5) / w)` with `w = m6 x + m7 y + m8`.
    pub inv_h: [f32; 9],
    /// Width of the result.
    pub width: u32,
    /// Height of the result.
    pub height: u32,
}

warp_operation!(WarpHomography, inv_h, warp_perspective);
