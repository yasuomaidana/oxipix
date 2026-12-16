//! Structural similarity of two resident grey pictures.
//!
//! Its result is one number, so it is not a [`GpuOp`](crate::GpuOp): it ends a chain, as [`orb`](crate::orb)
//! does. The pictures stay on the device, and only one sum for each column and block of rows is read back.

use crate::context::{GpuContext, compile};
use crate::{GpuChannels, GpuError, GpuImage};

const WGSL: &str = include_str!("../../shaders/quality/ssim.wgsl");
/// Rows of windows that one invocation adds up, as in the shader.
const BLOCK: u32 = 64;

/// The uniform of the shader.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    size: [u32; 4],
    weights: [f32; 12],
}

/// The eleven weights of `oxipix_imgproc::quality::ssim` (sigma 1.5), padded to three `vec4`s.
fn weights() -> [f32; 12] {
    let mut raw = [0.0f32; 12];
    for (i, weight) in raw.iter_mut().take(11).enumerate() {
        let d = i as f32 - 5.0;
        *weight = (-d * d / (2.0 * 1.5 * 1.5)).exp();
    }
    let total: f32 = raw.iter().sum();
    raw.map(|v| v / total)
}

/// `oxipix_imgproc::quality::ssim` of two [`GpuChannels::Gray`] images, blocking the thread, without reading
/// the pictures back. The device computes in `f32`, so the value is close to the CPU's (within 1e-4), not bit
/// equal. `None` when the sizes differ; pictures smaller than 11 x 11 give 1. Not available on `wasm32`: use
/// [`ssim_async`] there.
///
/// # Errors
///
/// [`GpuError`] for an image of another context or with another layout, a picture too large for the device, and
/// failures of the device.
///
/// # Examples
///
/// How much a blur changes a picture, with one upload and no picture read back:
///
/// ```
/// use oxipix_gpu::{GpuContext, ssim};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = ctx.upload(&image::GrayImage::new(64, 48))?;
/// let same = ssim(ctx, &page, &page)?.unwrap();
/// assert!((same - 1.0).abs() < 1e-6);
/// # Ok(())
/// # }
/// ```
#[cfg(not(target_arch = "wasm32"))]
pub fn ssim(ctx: &GpuContext, a: &GpuImage, b: &GpuImage) -> Result<Option<f64>, GpuError> {
    pollster::block_on(ssim_async(ctx, a, b))
}

/// [`ssim`] without blocking the browser.
///
/// # Errors
///
/// As [`ssim`].
pub async fn ssim_async(
    ctx: &GpuContext,
    a: &GpuImage,
    b: &GpuImage,
) -> Result<Option<f64>, GpuError> {
    for picture in [a, b] {
        if !std::sync::Arc::ptr_eq(&ctx.gpu, picture.gpu()) {
            return Err(GpuError::ForeignImage);
        }
        if picture.channels() != GpuChannels::Gray {
            return Err(GpuError::UnsupportedChannels(picture.channels()));
        }
    }
    let (width, height) = (a.width(), a.height());
    if (width, height) != (b.width(), b.height()) {
        return Ok(None);
    }
    if width < 11 || height < 11 {
        return Ok(Some(1.0));
    }
    let (inner, rows) = (width - 10, height - 10);
    let grid = (inner, rows.div_ceil(BLOCK));
    let len = u64::from(grid.0) * u64::from(grid.1) * 4;
    let gpu = &ctx.gpu;
    gpu.check_size(len)?;
    gpu.check_grid(grid, len)?;
    let params = Params {
        size: [inner, rows, a.words_per_row(), 0],
        weights: weights(),
    };
    let params = ctx.contents(bytemuck::bytes_of(&params), wgpu::BufferUsages::UNIFORM);
    let sums = gpu.storage(len);
    let pipeline = ctx
        .ssim
        .get_or_init(|| compile(&gpu.device, "oxipix ssim", WGSL));
    let mut encoder = gpu.encoder();
    let buffers = [a.buffer(), b.buffer(), &params, &sums];
    ctx.record(&mut encoder, pipeline, &buffers, grid);
    let bytes = gpu.read(encoder, &sums, len).await?;
    let (words, _) = bytes.as_chunks::<4>();
    let total: f64 = words
        .iter()
        .map(|word| f64::from(f32::from_le_bytes(*word)))
        .sum();
    Ok(Some(total / (f64::from(inner) * f64::from(rows))))
}
