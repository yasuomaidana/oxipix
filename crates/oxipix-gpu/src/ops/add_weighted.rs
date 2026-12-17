//! `alpha * x + beta * y + gamma` of two resident pictures.

use std::fmt;
use std::sync::Arc;

use image::GrayImage;
use oxipix_imgproc::arith::add_weighted;

use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use crate::{GpuChannels, GpuError, GpuImage};

/// `alpha * x + beta * y + gamma` per byte, saturated and rounded like [`oxipix_imgproc::arith::add_weighted`], its
/// CPU twin, and equal to it byte for byte. `x` is the picture of the chain and `y` the resident picture `other`, of
/// the same context, size and layout. Grey and RGBA; every channel is blended, alpha included.
///
/// `other` stays on the GPU and may be the result of an earlier chain. An interleaved RGB buffer can be uploaded as a
/// grey picture three times as wide, since every byte is blended on its own.
///
/// Native targets only: on `wasm32` a [`GpuImage`] cannot be shared between threads, as a [`GpuOp`] must be.
///
/// # Errors
///
/// A chain with this operation, and [`GpuOp::run_cpu`], fail with [`GpuError::InvalidInput`] (naming `other`) when
/// the sizes differ, and with [`GpuError::UnsupportedChannels`] when the layouts do. The CPU twin reads `other` back.
#[derive(Clone)]
pub struct AddWeighted {
    /// The second picture, `y`.
    pub other: Arc<GpuImage>,
    /// Factor of the chain's picture.
    pub alpha: f32,
    /// Factor of `other`.
    pub beta: f32,
    /// Added after the factors.
    pub gamma: f32,
}

impl fmt::Debug for AddWeighted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AddWeighted")
            .field("alpha", &self.alpha)
            .field("beta", &self.beta)
            .field("gamma", &self.gamma)
            .finish_non_exhaustive()
    }
}

impl AddWeighted {
    /// The CPU kernel on two flat buffers of bytes of the same length.
    fn blend(&self, x: Vec<u8>, y: Vec<u8>) -> Vec<u8> {
        let [x, y] = [x, y].map(|bytes| {
            let len = u32::try_from(bytes.len()).expect("a picture has fewer than 2^32 bytes");
            GrayImage::from_raw(len, 1, bytes).expect("one row of all the bytes")
        });
        add_weighted(&x, &y, (self.alpha, self.beta, self.gamma))
            .expect("buffers of the same length")
            .into_raw()
    }
}

impl Kernel for AddWeighted {
    fn step(&self, width: u32, height: u32) -> Step {
        self.step_for(width, height, GpuChannels::Rgba)
    }

    fn step_for(&self, width: u32, height: u32, channels: GpuChannels) -> Step {
        // The result of every pair of 8-bit values, from the CPU kernel: the shader only looks bytes up, so it
        // needs no floating point and cannot differ from the CPU.
        let table = self.blend(
            (0..=u16::MAX).map(|at| (at >> 8) as u8).collect(),
            (0..=u16::MAX).map(|at| at as u8).collect(),
        );
        let words = channels.words_per_row(width);
        let dims = [words, height, 0, 0];
        Step {
            kernel: KernelId::AddWeighted,
            uniforms: vec![bytemuck::cast_slice(&dims).to_vec()],
            tables: vec![table],
            grid: (words, height),
        }
    }

    fn second(&self) -> Option<&GpuImage> {
        Some(&self.other)
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, channels: GpuChannels) -> Vec<u8> {
        self.try_cpu(pixels, width, height, channels)
            .expect("the second picture can be read back")
    }

    fn try_cpu(&self, pixels: &[u8], _: u32, _: u32, _: GpuChannels) -> Result<Vec<u8>, GpuError> {
        Ok(self.blend(pixels.to_vec(), self.other.bytes_blocking()?))
    }
}

impl GpuOp for AddWeighted {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        Some(input)
    }
}
