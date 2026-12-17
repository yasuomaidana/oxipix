//! Binary threshold of resident grey pictures, with the level fixed or chosen by Otsu's method on the device.
//!
//! The level depends on the data, but it never has to leave the device: a pass counts the grey levels with
//! per-workgroup histograms, one invocation picks the level into a 257th word of the same small buffer, and the
//! writing pass reads it from there. The picture stays resident for the next operation.

use crate::GpuChannels;
use crate::context::GpuContext;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use crate::pool::PooledBuffer;
use oxipix_imgproc::threshold::{otsu_level, threshold_binary};

/// 255 where a grey pixel is above the level, 0 elsewhere (`THRESH_BINARY`): the level is fixed with
/// [`Threshold::binary`] or found with [`Threshold::otsu`] (`THRESH_OTSU`). Gray only.
///
/// The Otsu level is computed in `f32` on the device and in `f64` by the CPU twin; the two pick the same level
/// unless two levels' between-class variances agree to about seven digits.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GaussianBlur, GpuContext, Threshold};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let mask = ctx
///     .chain()
///     .then(GaussianBlur::new(1.0))
///     .then(Threshold::otsu())
///     .run(&ctx.upload(&page)?)?;
/// assert_eq!((mask.width(), mask.height()), (64, 48));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Threshold {
    level: Option<u8>,
}

impl Threshold {
    /// 255 where the pixel is above `level`.
    #[must_use]
    pub fn binary(level: u8) -> Self {
        Self { level: Some(level) }
    }

    /// 255 where the pixel is above the level that maximises the between-class variance of the picture.
    #[must_use]
    pub fn otsu() -> Self {
        Self { level: None }
    }
}

impl Kernel for Threshold {
    fn step(&self, width: u32, height: u32) -> Step {
        let words = GpuChannels::Gray.words_per_row(width);
        let params = [
            width,
            height,
            words,
            self.level.map_or(0, |l| u32::from(l) + 1),
        ];
        Step {
            kernel: KernelId::Threshold,
            uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
            tables: Vec::new(),
            grid: (words, height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let copy = image::GrayImage::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        let level = self.level.unwrap_or_else(|| otsu_level(&copy));
        threshold_binary(&copy, level).into_raw()
    }
}

impl GpuOp for Threshold {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Gray).then_some(input)
    }
}

/// The three passes: counting, choosing the level and writing.
pub(crate) struct Pipelines {
    histogram: wgpu::ComputePipeline,
    level: wgpu::ComputePipeline,
    write: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let source = include_str!("../shaders/filter/threshold.wgsl");
        let entry = |name| crate::context::compile_entry(device, "oxipix threshold", source, name);
        Self {
            histogram: entry("histogram"),
            level: entry("level"),
            write: entry("main"),
        }
    }
}

/// Records the passes of `step` from `src` to `dst`. The returned buffers must live until the encoder is
/// submitted.
pub(crate) fn record(
    context: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    step: &Step,
    (src, dst): (&wgpu::Buffer, &wgpu::Buffer),
) -> Vec<PooledBuffer> {
    let pipelines = context
        .threshold
        .get_or_init(|| Pipelines::new(&context.gpu.device));
    let params = context.contents(&step.uniforms[0], wgpu::BufferUsages::UNIFORM);
    // The fourth parameter is the fixed level plus one, or 0 for Otsu's.
    let fixed = u32::from_ne_bytes([
        step.uniforms[0][12],
        step.uniforms[0][13],
        step.uniforms[0][14],
        step.uniforms[0][15],
    ]);
    let stats = if fixed == 0 {
        let stats = context.gpu.storage(STATS_BYTES);
        encoder.clear_buffer(&stats, 0, None);
        stats
    } else {
        let mut words = [0u32; 257];
        words[256] = fixed - 1;
        context.contents(bytemuck::cast_slice(&words), wgpu::BufferUsages::STORAGE)
    };
    let buffers: [&wgpu::Buffer; 4] = [src, &params, &stats, dst];
    if fixed == 0 {
        context.record(encoder, &pipelines.histogram, &buffers, step.grid);
        context.record(encoder, &pipelines.level, &buffers, (1, 1));
    }
    context.record(encoder, &pipelines.write, &buffers, step.grid);
    vec![params, stats]
}

/// 256 counts and the level.
const STATS_BYTES: u64 = 257 * 4;
