//! `pyrDown` of resident pictures.

use crate::GpuChannels;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use image::{GrayImage, RgbaImage};
use oxipix_imgproc::pyramid::pyr_down;

/// WGSL source of the kernel.
pub(crate) const WGSL: &str = include_str!("../../shaders/pyramid/pyr_down.wgsl");

/// Halves both sides (rounding up) after the binomial blur of `cv::pyrDown`, equal byte for byte to
/// [`oxipix_imgproc::pyramid::pyr_down`], its CPU twin. Gray and RGBA; alpha is smoothed like the colour channels.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GpuContext, PyrDown};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 47);
/// let out = ctx.chain().then(PyrDown).then(PyrDown).run(&ctx.upload(&page)?)?;
/// assert_eq!((out.width(), out.height()), (16, 12));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PyrDown;

impl Kernel for PyrDown {
    fn step(&self, width: u32, height: u32) -> Step {
        self.step_for(width, height, GpuChannels::Rgba)
    }

    fn step_for(&self, width: u32, height: u32, channels: GpuChannels) -> Step {
        let (out_width, out_height) = self.output_size(width, height);
        let out_words = channels.words_per_row(out_width);
        let params = [
            width,
            height,
            out_width,
            out_height,
            channels.words_per_row(width),
            out_words,
            u32::from(channels == GpuChannels::Gray),
            0,
        ];
        Step {
            kernel: KernelId::PyrDown,
            uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
            tables: Vec::new(),
            grid: (out_words, out_height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, channels: GpuChannels) -> Vec<u8> {
        match channels {
            GpuChannels::Gray => {
                let image = GrayImage::from_raw(width, height, pixels.to_vec())
                    .expect("buffer matches dimensions");
                pyr_down(&image).into_raw()
            }
            GpuChannels::Rgba => {
                let image = RgbaImage::from_raw(width, height, pixels.to_vec())
                    .expect("buffer matches dimensions");
                pyr_down(&image).into_raw()
            }
        }
    }
}

impl GpuOp for PyrDown {
    fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        (width.div_ceil(2), height.div_ceil(2))
    }

    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        Some(input)
    }
}
