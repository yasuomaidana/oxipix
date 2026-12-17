//! Canny edges of resident grey pictures.
//!
//! Unlike the other operations this one records several passes and needs a scratch buffer of its own, one word per
//! pixel, for the union-find that does the hysteresis on the device.

use crate::GpuChannels;
use crate::context::GpuContext;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use crate::pool::PooledBuffer;
use oxipix_imgproc::canny::canny_from_gradients;
use oxipix_imgproc::gradient::{sobel_x, sobel_y};

/// Canny edges (255, else 0) of a grey picture as it is: 3x3 Sobel, non-maximum suppression and hysteresis with
/// the thresholds `low` and `high` on `sqrt(gx^2 + gy^2)`. It equals the CPU `canny_from_gradients` of the Sobel
/// responses on every byte; chain [`GaussianBlur::new(1.4)`](crate::GaussianBlur) before it for the CPU
/// `canny::canny`. Gray only.
///
/// The hysteresis runs on the device too, so the edge map stays resident for the next operation. It needs a
/// scratch buffer of four bytes per pixel.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{Canny, GaussianBlur, GpuContext};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let chain = ctx.chain().then(GaussianBlur::new(1.4)).then(Canny { low: 50.0, high: 150.0 });
/// let edges = chain.run(&ctx.upload(&page)?)?.download::<image::Luma<u8>>()?;
/// assert_eq!(edges.dimensions(), (64, 48));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Canny {
    /// Weakest edge strength that can be part of an edge.
    pub low: f32,
    /// Weakest edge strength that starts an edge.
    pub high: f32,
}

/// Larger than `sqrt(gx^2 + gy^2)` of any 8-bit picture (`1020 * sqrt(2)`).
const BEYOND: f32 = 1443.0;

/// The smallest integer whose `f32` square root is at least `threshold`; `u32::MAX` when no magnitude is.
fn min_square(threshold: f32) -> u32 {
    if threshold <= 0.0 {
        return 0;
    }
    if threshold.is_nan() || threshold > BEYOND {
        return u32::MAX;
    }
    let mut n = (threshold * threshold) as u32;
    while n > 0 && ((n - 1) as f32).sqrt() >= threshold {
        n -= 1;
    }
    while (n as f32).sqrt() < threshold {
        n += 1;
    }
    n
}

impl Kernel for Canny {
    fn step(&self, width: u32, height: u32) -> Step {
        let (low, high) = (self.low.min(self.high), self.low.max(self.high));
        let words = GpuChannels::Gray.words_per_row(width);
        let params: [u32; 8] = [
            width,
            height,
            words,
            min_square(low),
            min_square(high),
            0,
            0,
            0,
        ];
        Step {
            kernel: KernelId::Canny,
            uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
            tables: Vec::new(),
            grid: (width, height),
        }
    }

    fn scratch_len(&self, width: u32, height: u32) -> u64 {
        (u64::from(width) * u64::from(height)).saturating_mul(4)
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let copy = image::GrayImage::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        canny_from_gradients(&sobel_x(&copy), &sobel_y(&copy), self.low, self.high).into_raw()
    }
}

impl GpuOp for Canny {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Gray).then_some(input)
    }
}

/// The four passes, in the order they run.
pub(crate) struct Pipelines([wgpu::ComputePipeline; 4]);

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("oxipix canny"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/detect/canny.wgsl").into()),
        });
        Self(["classify", "link", "mark", "emit"].map(|entry| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        }))
    }
}

/// Records the passes of `step` from `src` to `dst`. The returned buffers must live until the encoder is
/// submitted.
///
/// The chain has checked the size of the scratch buffer through [`Kernel::scratch_len`].
pub(crate) fn record(
    context: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    step: &Step,
    (src, dst): (&wgpu::Buffer, &wgpu::Buffer),
) -> Vec<PooledBuffer> {
    let pipelines = context
        .canny
        .get_or_init(|| Pipelines::new(&context.gpu.device));
    let (width, height) = step.grid;
    let params = context.contents(&step.uniforms[0], wgpu::BufferUsages::UNIFORM);
    let parent = context
        .gpu
        .storage(u64::from(width) * u64::from(height) * 4);
    let buffers: [&wgpu::Buffer; 4] = [src, &params, &parent, dst];
    let words = GpuChannels::Gray.words_per_row(width);
    let grids = [(words, height), step.grid, step.grid, (words, height)];
    for (pipeline, grid) in pipelines.0.iter().zip(grids) {
        context.record(encoder, pipeline, &buffers, grid);
    }
    vec![params, parent]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thresholds_become_the_first_square_that_passes() {
        for threshold in [0.5f32, 1.0, 1.5, 50.0, 150.0, 1020.0, 1442.4] {
            let n = min_square(threshold);
            assert!((n as f32).sqrt() >= threshold, "{threshold}: {n}");
            assert!(((n - 1) as f32).sqrt() < threshold, "{threshold}: {n}");
        }
        assert_eq!((min_square(-3.0), min_square(0.0)), (0, 0));
        assert_eq!(min_square(f32::NAN), u32::MAX);
        assert_eq!(min_square(f32::INFINITY), u32::MAX);
    }
}
