//! Perspective warp on a resident picture, equal to [`oxipix_imgproc::geometry::warp::warp_perspective`].

use crate::op::sealed::{Kernel, KernelId, Step};
use crate::{GpuChannels, GpuOp};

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

impl Kernel for WarpHomography {
    fn step(&self, width: u32, height: u32) -> Step {
        let mut uniforms = [0u32; 16];
        uniforms[..4].copy_from_slice(&[width, height, self.width, self.height]);
        uniforms[4..13].copy_from_slice(&self.inv_h.map(f32::to_bits));
        Step {
            kernel: KernelId::WarpHomography,
            uniforms: vec![bytemuck::cast_slice(&uniforms).to_vec()],
            tables: Vec::new(),
            grid: (self.width, self.height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let copy = image::RgbaImage::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        oxipix_imgproc::geometry::warp::warp_perspective(
            &copy,
            &self.inv_h,
            (self.width, self.height),
        )
        .into_raw()
    }
}

impl GpuOp for WarpHomography {
    fn output_size(&self, _: u32, _: u32) -> (u32, u32) {
        (self.width, self.height)
    }
}
