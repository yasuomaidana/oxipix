//! Sobel derivatives of resident grey pictures, as the 8-bit magnitude pictures of the CPU.

use super::laplacian::Pipelines;
use crate::GpuChannels;
use crate::context::GpuContext;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use crate::pool::PooledBuffer;
use oxipix_imgproc::gradient::{normalize_abs, scale_abs, sobel_x, sobel_y};

/// WGSL source of both passes.
const WGSL: &str = concat!(
    include_str!("../../shaders/filter/derivative.wgsl"),
    include_str!("../../shaders/filter/sobel.wgsl"),
);

/// The 3x3 Sobel derivative (`cv::Sobel`, `ksize = 3`) of a grey picture as a grey picture, equal to the CPU on
/// every byte: by default `scale_abs(sobel_x(x))`, the magnitude saturated to 255 (`cv::convertScaleAbs`). Gray
/// only.
///
/// The signed 16-bit response is computed on the device but never stored there, so a later operation sees the
/// magnitude only: the sign and the values above 255 are not available. Use
/// [`oxipix_imgproc::gradient::sobel_x`] on the CPU for those.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GaussianBlur, GpuContext, Sobel, Threshold};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let edges = ctx
///     .chain()
///     .then(GaussianBlur::new(1.0))
///     .then(Sobel::x())
///     .then(Threshold::otsu())
///     .run(&ctx.upload(&page)?)?
///     .download::<image::Luma<u8>>()?;
/// assert_eq!(edges.dimensions(), (64, 48));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sobel {
    along_y: bool,
    normalized: bool,
}

impl Sobel {
    /// The derivative along x, `[1 2 1]^T * [-1 0 1]`: it responds to vertical edges.
    #[must_use]
    pub fn x() -> Self {
        Self {
            along_y: false,
            normalized: false,
        }
    }

    /// The derivative along y, `[-1 0 1]^T * [1 2 1]`: it responds to horizontal edges.
    #[must_use]
    pub fn y() -> Self {
        Self {
            along_y: true,
            normalized: false,
        }
    }

    /// `normalize_abs` instead of `scale_abs`: the magnitude scaled so that the strongest response of the
    /// picture is 255. Two passes, both on the device.
    #[must_use]
    pub fn normalized(self) -> Self {
        Self {
            normalized: true,
            ..self
        }
    }
}

impl Kernel for Sobel {
    fn step(&self, width: u32, height: u32) -> Step {
        let words = GpuChannels::Gray.words_per_row(width);
        let params = [width, height, words, u32::from(self.along_y)];
        // What the magnitude is divided by after scaling by 255; the measuring pass raises 1 to the strongest.
        let strongest: u32 = if self.normalized { 1 } else { 255 };
        Step {
            kernel: KernelId::Sobel {
                normalized: self.normalized,
            },
            uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
            tables: vec![strongest.to_ne_bytes().to_vec()],
            grid: (words, height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let copy = image::GrayImage::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        let derivative = if self.along_y { sobel_y } else { sobel_x };
        let view = if self.normalized {
            normalize_abs
        } else {
            scale_abs
        };
        view(&derivative(&copy)).into_raw()
    }
}

impl GpuOp for Sobel {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Gray).then_some(input)
    }
}

/// Records the passes of `step` from `src` to `dst`, compiling the pipelines on first use. The returned buffers
/// must live until the encoder is submitted.
pub(crate) fn record(
    context: &GpuContext,
    encoder: &mut wgpu::CommandEncoder,
    step: &Step,
    (src, dst): (&wgpu::Buffer, &wgpu::Buffer),
) -> Vec<PooledBuffer> {
    let pipelines = context
        .sobel
        .get_or_init(|| Pipelines::compile(&context.gpu.device, "oxipix sobel", WGSL));
    let params = context.contents(&step.uniforms[0], wgpu::BufferUsages::UNIFORM);
    let strongest = context.contents(&step.tables[0], wgpu::BufferUsages::STORAGE);
    let buffers: [&wgpu::Buffer; 4] = [src, &params, &strongest, dst];
    if matches!(step.kernel, KernelId::Sobel { normalized: true }) {
        context.record(encoder, &pipelines.measure, &buffers, step.grid);
    }
    context.record(encoder, &pipelines.write, &buffers, step.grid);
    vec![params, strongest]
}
