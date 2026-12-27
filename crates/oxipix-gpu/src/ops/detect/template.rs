//! Template matching of a resident grey picture.
//!
//! The scores are a float picture, which a resident picture (bytes) cannot hold, so the operation ends a chain, as
//! [`hough_lines`](crate::hough_lines) does: the picture stays on the device, the template goes up with the call
//! and the score map is read back once. Each window is scored by summing over the template, which on a GPU beats
//! the transforms the CPU twin uses for the template sizes that matter.

use image::{GrayImage, ImageBuffer, Luma};
use oxipix_imgproc::template::{Method, Scores};

use crate::context::{GpuContext, compile};
use crate::{GpuChannels, GpuError, GpuImage};

/// The one pass.
pub(crate) struct Pipelines {
    pass: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let source = include_str!("../../shaders/detect/template.wgsl");
        Self {
            pass: compile(device, "oxipix template matching", source),
        }
    }
}

fn method_code(method: Method) -> u32 {
    match method {
        Method::Sse => 0,
        Method::SseNormalized => 1,
        Method::Ccorr => 2,
        Method::CcorrNormalized => 3,
    }
}

/// `oxipix_imgproc::template::match_template` of a [`GpuChannels::Gray`] picture, blocking the thread: the same
/// scores up to rounding (the CPU twin transforms, which needs the feature `fft` there; this sums), `None` when the
/// template is empty or larger than the picture. The picture is not read back. Not available on `wasm32`: use
/// [`match_template_async`] there.
///
/// # Errors
///
/// [`GpuError`] for a picture of another context or with another layout, scores too large for the device, and
/// failures of the device.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GpuContext, match_template};
/// use oxipix_imgproc::template::Method;
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let picture = image::GrayImage::from_fn(32, 24, |x, y| image::Luma([(x * 7 + y * 3) as u8]));
/// let template = image::imageops::crop_imm(&picture, 5, 4, 8, 8).to_image();
/// let scores = match_template(ctx, &ctx.upload(&picture)?, &template, Method::Sse)?.unwrap();
/// assert!(scores.get_pixel(5, 4).0[0] < 1.0);
/// # Ok(())
/// # }
/// ```
#[cfg(not(target_arch = "wasm32"))]
pub fn match_template(
    ctx: &GpuContext,
    picture: &GpuImage,
    template: &GrayImage,
    method: Method,
) -> Result<Option<Scores>, GpuError> {
    pollster::block_on(match_template_async(ctx, picture, template, method))
}

/// [`match_template`] without blocking the browser.
///
/// # Errors
///
/// As [`match_template`].
pub async fn match_template_async(
    ctx: &GpuContext,
    picture: &GpuImage,
    template: &GrayImage,
    method: Method,
) -> Result<Option<Scores>, GpuError> {
    if !std::sync::Arc::ptr_eq(&ctx.gpu, picture.gpu()) {
        return Err(GpuError::ForeignImage);
    }
    if picture.channels() != GpuChannels::Gray {
        return Err(GpuError::UnsupportedChannels(picture.channels()));
    }
    let ((w, h), (tw, th)) = ((picture.width(), picture.height()), template.dimensions());
    if tw == 0 || th == 0 || tw > w || th > h {
        return Ok(None);
    }
    let (positions, rows) = (w - tw + 1, h - th + 1);
    let len = u64::from(positions) * u64::from(rows) * 4;
    let gpu = &ctx.gpu;
    gpu.check_size(len)?;
    gpu.check_grid((positions.div_ceil(4), rows), len)?;
    let pipelines = ctx.template.get_or_init(|| Pipelines::new(&gpu.device));
    let energy: u64 = template.as_raw().iter().map(|p| u64::from(*p).pow(2)).sum();
    let words = tw.div_ceil(4);
    let params: [u32; 8] = [
        picture.words_per_row(),
        tw,
        words,
        th,
        positions,
        rows,
        method_code(method),
        (energy as f32).to_bits(),
    ];
    let params = ctx.contents(bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM);
    // Four pixels to a word, each row padded with zeros to a whole word.
    let packed: Vec<u32> = template
        .as_raw()
        .chunks_exact(tw as usize)
        .flat_map(|row| {
            row.chunks(4)
                .map(|c| c.iter().rev().fold(0u32, |w, p| (w << 8) | u32::from(*p)))
        })
        .collect();
    let template = ctx.contents(bytemuck::cast_slice(&packed), wgpu::BufferUsages::STORAGE);
    let scores = gpu.storage(len);
    let mut encoder = gpu.encoder();
    let bound = [picture.buffer(), &params, &template, &scores];
    ctx.record(
        &mut encoder,
        &pipelines.pass,
        &bound,
        (positions.div_ceil(4), rows),
    );
    let bytes = gpu.read(encoder, &scores, len).await?;
    let data = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok(ImageBuffer::<Luma<f32>, Vec<f32>>::from_raw(
        positions, rows, data,
    ))
}
