//! `filter2d` of resident grey and RGBA pictures.

use crate::GpuChannels;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use oxipix_imgproc::filter2d::IntegerKernel;

/// WGSL source of the kernel.
pub(crate) const WGSL: &str = include_str!("../../shaders/filter/filter2d.wgsl");

/// Correlation with a square kernel and repeated edge pixels, equal to the CPU
/// [`filter2d`](oxipix_imgproc::filter2d::filter2d) on every byte. Gray and RGBA; alpha is filtered like the
/// colour channels.
///
/// The GPU sums integers, so the kernel must have an integer form that provably gives the bytes of the `f32`
/// reference ([`IntegerKernel`]): weights of either sign that are small whole multiples of one scale (a box, a
/// binomial Gaussian, a sharpen or derivative kernel), 3, 5 or 7 taps on a side, and no rounding tie. [`Filter2d::new`] returns `None` for any
/// other kernel, which the CPU function still handles.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{Filter2d, GpuContext};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let op = Filter2d::new(&[1.0 / 25.0; 25], 5).expect("a box kernel has an integer form");
/// let out = ctx.chain().then(op).run(&ctx.upload(&page)?)?;
/// assert_eq!((out.width(), out.height()), (64, 48));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Debug)]
pub struct Filter2d {
    kernel: IntegerKernel,
}

impl Filter2d {
    /// The operation for `kernel` (`side * side` row-major weights), or `None` when it has no proven integer form.
    #[must_use]
    pub fn new(kernel: &[f32], side: usize) -> Option<Self> {
        if side.is_multiple_of(2) || kernel.len() != side * side {
            return None;
        }
        IntegerKernel::new(kernel, side).map(|kernel| Self { kernel })
    }

    /// The uniform block of the shader: size, layout, conversion and weights.
    fn params(&self, width: u32, height: u32, channels: GpuChannels) -> [u32; 60] {
        let mut params = [0u32; 60];
        let head = [
            width,
            height,
            channels.words_per_row(width),
            (self.kernel.side() / 2) as u32,
            u32::from(channels == GpuChannels::Gray),
            self.kernel.multiplier(),
            self.kernel.shift(),
        ];
        params[..head.len()].copy_from_slice(&head);
        for (slot, weight) in params[8..].iter_mut().zip(self.kernel.weights()) {
            // Two's complement: the shader sums modulo 2^32 and reads the sum as signed.
            *slot = i32::from(*weight).cast_unsigned();
        }
        params
    }
}

impl Kernel for Filter2d {
    fn step(&self, width: u32, height: u32) -> Step {
        self.step_for(width, height, GpuChannels::Rgba)
    }

    fn step_for(&self, width: u32, height: u32, channels: GpuChannels) -> Step {
        let params = self.params(width, height, channels);
        let grid = (channels.words_per_row(width), height);
        Step {
            kernel: KernelId::Filter2d,
            uniforms: vec![bytemuck::bytes_of(&params).to_vec()],
            tables: Vec::new(),
            grid,
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, channels: GpuChannels) -> Vec<u8> {
        let count = usize::from(channels.count());
        let row_len = width as usize * count;
        self.kernel
            .apply(&pixels[..row_len * height as usize], row_len, count)
    }
}

impl GpuOp for Filter2d {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        Some(input)
    }
}
