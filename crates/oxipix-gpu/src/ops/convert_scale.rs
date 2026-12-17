//! `alpha * x + beta` on resident pictures.

use image::GrayImage;
use oxipix_imgproc::arith::convert_scale;

use crate::GpuChannels;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};

/// `alpha * x + beta` per byte, saturated and rounded like [`oxipix_imgproc::arith::convert_scale`], its CPU twin,
/// and equal to it byte for byte. Grey and RGBA; every channel is scaled, alpha included.
///
/// An interleaved RGB buffer can be uploaded as a grey picture three times as wide, since every byte is scaled
/// on its own.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvertScale {
    /// Factor applied to every value.
    pub alpha: f32,
    /// Added after the factor.
    pub beta: f32,
}

impl ConvertScale {
    /// The CPU kernel on a flat buffer of bytes.
    fn scale(&self, bytes: Vec<u8>) -> Vec<u8> {
        let len = u32::try_from(bytes.len()).expect("a picture has fewer than 2^32 bytes");
        let flat = GrayImage::from_raw(len, 1, bytes).expect("one row of all the bytes");
        convert_scale(&flat, self.alpha, self.beta).into_raw()
    }
}

impl Kernel for ConvertScale {
    fn step(&self, width: u32, height: u32) -> Step {
        self.step_for(width, height, GpuChannels::Rgba)
    }

    fn step_for(&self, width: u32, height: u32, channels: GpuChannels) -> Step {
        // The result of every 8-bit value, from the CPU kernel: the shader only looks bytes up, so it needs no
        // floating point and cannot differ from the CPU.
        let table: Vec<u32> = self
            .scale((0..=255).collect())
            .into_iter()
            .map(u32::from)
            .collect();
        let words = channels.words_per_row(width);
        let dims = [words, height, 0, 0];
        Step {
            kernel: KernelId::ConvertScale,
            uniforms: vec![bytemuck::cast_slice(&dims).to_vec()],
            tables: vec![bytemuck::cast_slice(&table).to_vec()],
            grid: (words, height),
        }
    }

    fn cpu(&self, pixels: &[u8], _: u32, _: u32, _: GpuChannels) -> Vec<u8> {
        self.scale(pixels.to_vec())
    }
}

impl GpuOp for ConvertScale {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        Some(input)
    }
}
