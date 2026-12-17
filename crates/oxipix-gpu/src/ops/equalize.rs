//! Histogram equalisation of resident grey pictures.
//!
//! Four passes on the device (clear, count, table, apply) with a scratch buffer of 2 KiB, so the picture never
//! leaves it.

use crate::GpuChannels;
use crate::context::{GpuContext, compile_entry};
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use crate::pool::PooledBuffer;
use image::GrayImage;
use oxipix_imgproc::equalize::equalize_hist;

/// WGSL source of the four passes.
const WGSL: &str = include_str!("../shaders/filter/equalize.wgsl");

/// Histogram equalisation (`cv::equalizeHist`) of a grey picture as a grey picture, equal to the CPU
/// [`equalize_hist`] on every byte. A flat picture is returned as it is.
///
/// The histogram, the table and the lookup run on the device, so the picture stays resident for the next
/// operation. Gray only.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{EqualizeHist, GaussianBlur, GpuContext};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let out = ctx
///     .chain()
///     .then(EqualizeHist)
///     .then(GaussianBlur::new(1.0))
///     .run(&ctx.upload(&page)?)?;
/// assert_eq!((out.width(), out.height()), (64, 48));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EqualizeHist;

impl Kernel for EqualizeHist {
    fn step(&self, width: u32, height: u32) -> Step {
        let words = GpuChannels::Gray.words_per_row(width);
        let pixels = width.saturating_mul(height);
        let params = [width, height, words, pixels];
        Step {
            kernel: KernelId::Equalize,
            uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
            tables: Vec::new(),
            grid: (words, height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let picture =
            GrayImage::from_raw(width, height, pixels.to_vec()).expect("buffer matches dimensions");
        equalize_hist(&picture).into_raw()
    }
}

impl GpuOp for EqualizeHist {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Gray).then_some(input)
    }
}

/// The four passes, in the order they run.
pub(crate) struct Pipelines([wgpu::ComputePipeline; 4]);

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        Self(
            ["clear", "count", "table", "apply"]
                .map(|entry| compile_entry(device, "oxipix equalize", WGSL, entry)),
        )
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
        .equalize
        .get_or_init(|| Pipelines::new(&context.gpu.device));
    let params = context.contents(&step.uniforms[0], wgpu::BufferUsages::UNIFORM);
    let scratch = context.gpu.storage(512 * 4);
    let buffers: [&wgpu::Buffer; 4] = [src, &params, &scratch, dst];
    let grids = [(16, 16), step.grid, (16, 16), step.grid];
    for (pipeline, grid) in pipelines.0.iter().zip(grids) {
        context.record(encoder, pipeline, &buffers, grid);
    }
    vec![params, scratch]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The one place where the CPU's `f64` arithmetic and the integer rounding of the shader could part: a level
    /// that falls exactly half-way between two table values. Exact halves are `s / (2 d)` for odd `s` below
    /// `2 d` and `d` dividing 255 (lowest terms, as `510 s = (2 k + 1) t` forces), and the CPU rounds each up.
    #[test]
    fn exact_halves_round_up() {
        for d in (1..=255u32).filter(|d| 255 % d == 0) {
            let t = 2 * d;
            for s in (1..t).step_by(2) {
                let pixels: Vec<u8> = std::iter::once(0)
                    .chain((0..s).map(|_| 1))
                    .chain((s..t).map(|_| 2))
                    .collect();
                let image = GrayImage::from_raw(t + 1, 1, pixels).expect("t + 1 pixels");
                let level = u32::from(equalize_hist(&image).get_pixel(1, 0).0[0]);
                assert_eq!(level, (510 * s + t) / (2 * t), "{s}/{t}");
            }
        }
    }
}
