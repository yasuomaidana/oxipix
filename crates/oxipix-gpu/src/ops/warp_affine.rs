//! Affine warp on a resident picture, equal to [`oxipix_imgproc::geometry::warp::warp_affine`].

/// Bilinear affine warp into a `width` x `height` picture; positions outside the source are black (transparent).
/// RGBA only. CPU twin: [`oxipix_imgproc::geometry::warp::warp_affine`], which it equals on every byte.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpAffine {
    /// `[a, b, c, d, e, f]`, taking destination `(x, y)` to the source position
    /// `(a x + b y + c, d x + e y + f)`.
    pub inv: [f32; 6],
    /// Width of the result.
    pub width: u32,
    /// Height of the result.
    pub height: u32,
}

warp_operation!(WarpAffine, inv, warp_affine);
