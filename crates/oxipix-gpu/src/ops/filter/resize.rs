//! `resize` with `INTER_LINEAR` of resident pictures.

use crate::GpuChannels;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use image::{ImageBuffer, Luma, Pixel, Rgba};
use oxipix_imgproc::geometry::resize::{ResizeCompat, portable_axis, resize};

/// WGSL source of the kernel.
pub(crate) const WGSL: &str = include_str!("../../shaders/pyramid/resize_linear.wgsl");

/// Bilinear resize of OpenCV's generic code (`INTER_LINEAR`, 11-bit weights), equal byte for byte to
/// [`oxipix_imgproc::geometry::resize::resize`] with [`ResizeCompat::Portable`], its CPU twin. Gray and RGBA; alpha
/// is blended like the colour channels. [`ResizeExact`](crate::ResizeExact) is the `INTER_LINEAR_EXACT` kind.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GpuContext, Resize};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 47);
/// let out = ctx.chain().then(Resize { width: 40, height: 30 }).run(&ctx.upload(&page)?)?;
/// assert_eq!((out.width(), out.height()), (40, 30));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resize {
    /// Width of the result.
    pub width: u32,
    /// Height of the result.
    pub height: u32,
}

impl Kernel for Resize {
    fn step(&self, width: u32, height: u32) -> Step {
        self.step_for(width, height, GpuChannels::Rgba)
    }

    fn step_for(&self, width: u32, height: u32, channels: GpuChannels) -> Step {
        let out_words = channels.words_per_row(self.width);
        let params = [
            width,
            height,
            self.width,
            self.height,
            channels.words_per_row(width),
            out_words,
            u32::from(channels == GpuChannels::Gray),
            0,
        ];
        let mut taps = portable_axis(width as usize, self.width as usize, true);
        taps.extend(portable_axis(height as usize, self.height as usize, false));
        Step {
            kernel: KernelId::ResizeLinear,
            uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
            tables: vec![bytemuck::cast_slice(&taps).to_vec()],
            grid: (out_words, self.height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, channels: GpuChannels) -> Vec<u8> {
        match channels {
            GpuChannels::Gray => self.twin::<Luma<u8>>(pixels, (width, height)),
            GpuChannels::Rgba => self.twin::<Rgba<u8>>(pixels, (width, height)),
        }
    }
}

impl Resize {
    /// The CPU twin on a picture of pixel type `P`.
    fn twin<P: Pixel<Subpixel = u8>>(&self, pixels: &[u8], (width, height): (u32, u32)) -> Vec<u8> {
        let image = ImageBuffer::<P, _>::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        resize(&image, self.width, self.height, ResizeCompat::Portable).into_raw()
    }
}

impl GpuOp for Resize {
    fn output_size(&self, _: u32, _: u32) -> (u32, u32) {
        (self.width, self.height)
    }

    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        Some(input)
    }
}
