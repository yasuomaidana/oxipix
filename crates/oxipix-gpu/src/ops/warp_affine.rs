//! Affine warp on a resident picture, equal to [`oxipix_imgproc::geometry::warp::warp_affine`].

use crate::op::sealed::{Kernel, KernelId, Step};
use crate::{GpuChannels, GpuOp};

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

impl Kernel for WarpAffine {
    fn step(&self, width: u32, height: u32) -> Step {
        let m = self.inv.map(f32::to_bits);
        let uniforms: [u32; 12] = [
            width,
            height,
            self.width,
            self.height,
            m[0],
            m[1],
            m[2],
            m[3],
            m[4],
            m[5],
            0,
            0,
        ];
        Step {
            kernel: KernelId::WarpAffine,
            uniforms: vec![bytemuck::cast_slice(&uniforms).to_vec()],
            tables: Vec::new(),
            grid: (self.width, self.height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let copy = image::RgbaImage::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        oxipix_imgproc::geometry::warp::warp_affine(&copy, &self.inv, (self.width, self.height))
            .into_raw()
    }
}

impl GpuOp for WarpAffine {
    fn output_size(&self, _: u32, _: u32) -> (u32, u32) {
        (self.width, self.height)
    }
}
