//! Remap of a resident picture, equal to [`oxipix_imgproc::geometry::warp::remap`].

use crate::op::sealed::{Kernel, KernelId, Step};
use oxipix_imgproc::geometry::warp;

/// Bilinear remap into a `width` x `height` picture: destination pixel `(x, y)` takes the source picture at
/// `map[y * width + x]`; positions outside the source are black (transparent). RGBA only. CPU twin:
/// [`oxipix_imgproc::geometry::warp::remap`], which it equals on every byte.
///
/// The map is uploaded on every run, eight bytes a pixel, and must fit one storage binding.
///
/// Running or planning the operation panics if `map` does not hold one position per destination pixel, as the CPU
/// function does.
#[derive(Clone, Debug, PartialEq)]
pub struct Remap {
    /// The source position `(column, row)` of each destination pixel, row by row.
    pub map: Vec<(f32, f32)>,
    /// Width of the result.
    pub width: u32,
    /// Height of the result.
    pub height: u32,
}

impl Kernel for Remap {
    fn step(&self, width: u32, height: u32) -> Step {
        assert_eq!(
            self.map.len(),
            self.width as usize * self.height as usize,
            "remap takes one source position per destination pixel"
        );
        let positions: Vec<f32> = self.map.iter().flat_map(|&(u, v)| [u, v]).collect();
        Step {
            kernel: KernelId::Remap,
            uniforms: vec![
                bytemuck::cast_slice(&[width, height, self.width, self.height]).to_vec(),
            ],
            tables: vec![bytemuck::cast_slice(&positions).to_vec()],
            grid: (self.width, self.height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: crate::GpuChannels) -> Vec<u8> {
        super::on_rgba(pixels, width, height, |picture| {
            warp::remap(picture, &self.map, (self.width, self.height))
        })
    }
}

impl crate::GpuOp for Remap {
    fn output_size(&self, _: u32, _: u32) -> (u32, u32) {
        (self.width, self.height)
    }
}
