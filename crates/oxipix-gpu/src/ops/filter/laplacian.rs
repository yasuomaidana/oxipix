//! Laplacian of resident grey pictures, as the 8-bit magnitude pictures of the CPU.

use crate::GpuChannels;
use crate::context::compile_entry;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use oxipix_imgproc::gradient::{laplacian, normalize_abs, scale_abs};

/// WGSL source of both passes.
const WGSL: &str = concat!(
    include_str!("../../shaders/filter/derivative.wgsl"),
    include_str!("../../shaders/filter/laplacian.wgsl"),
);

/// The measuring pass of a normalized Laplacian and the writing pass of both kinds.
pub(crate) struct Pipelines {
    pub(crate) measure: wgpu::ComputePipeline,
    pub(crate) write: wgpu::ComputePipeline,
}

impl Pipelines {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        Self::compile(device, "oxipix laplacian", WGSL)
    }

    /// Both entry points of a shader that starts with `derivative.wgsl`.
    pub(crate) fn compile(device: &wgpu::Device, label: &str, source: &str) -> Self {
        let entry = |name| compile_entry(device, label, source, name);
        Self {
            measure: entry("measure"),
            write: entry("main"),
        }
    }
}

/// The 4-neighbour Laplacian (`cv::Laplacian`, `ksize = 1`) of a grey picture as a grey picture, equal to the
/// CPU on every byte. The signed 16-bit response itself cannot stay on the device.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GaussianBlur, GpuContext, Laplacian};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let edges = ctx
///     .chain()
///     .then(GaussianBlur::new(1.0))
///     .then(Laplacian::normalized())
///     .run(&ctx.upload(&page)?)?;
/// assert_eq!((edges.width(), edges.height()), (64, 48));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Laplacian {
    normalized: bool,
}

impl Laplacian {
    /// `normalize_abs(laplacian(x))`: the magnitude scaled so that the strongest response of the picture is 255.
    /// Two passes, both on the device.
    #[must_use]
    pub fn normalized() -> Self {
        Self { normalized: true }
    }

    /// `scale_abs(laplacian(x))` (`cv::convertScaleAbs`): the magnitude saturated to 255.
    #[must_use]
    pub fn absolute() -> Self {
        Self { normalized: false }
    }
}

impl Kernel for Laplacian {
    fn step(&self, width: u32, height: u32) -> Step {
        let words = GpuChannels::Gray.words_per_row(width);
        let params = [width, height, words, 0];
        let (kernel, strongest) = if self.normalized {
            (KernelId::LaplacianNormalized, 1u32)
        } else {
            (KernelId::LaplacianAbsolute, 255u32)
        };
        Step {
            kernel,
            uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
            tables: vec![strongest.to_ne_bytes().to_vec()],
            grid: (words, height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let copy = image::GrayImage::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        let view = if self.normalized {
            normalize_abs
        } else {
            scale_abs
        };
        view(&laplacian(&copy)).into_raw()
    }
}

impl GpuOp for Laplacian {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Gray).then_some(input)
    }
}
