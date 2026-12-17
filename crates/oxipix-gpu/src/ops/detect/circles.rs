//! The circle transform of a resident grey picture.
//!
//! Its result is a list, so it is not a [`GpuOp`](crate::GpuOp): it ends a chain, as [`hough_lines`](crate::hough_lines)
//! does. The edges, the smoothed picture, the votes, the candidate centres and the radius of each stay on the
//! device, and only the list of candidates is read back; the choice among them (strongest first, none closer than
//! `min_distance`) is the CPU's.

use std::cmp::Reverse;

use crate::context::{GpuContext, compile};
use crate::{Canny, GaussianBlur, GpuChannels, GpuError, GpuImage};
use oxipix_imgproc::hough::{Circle, CircleParams};

/// Radii the radius pass has room for: its bins are `max_radius + 3` words of workgroup memory.
const MAX_RADIUS: u32 = 509;
/// Words of a candidate in the list: votes, position and radius.
const ENTRY: u64 = 3;
/// Sigma of the picture the gradient directions are taken from, as on the CPU.
const DIRECTION_SIGMA: f32 = 2.0;
/// Sigma of the Canny pre-smoothing of `canny::canny`.
const CANNY_SIGMA: f32 = 1.4;

/// The three passes, in the order they run.
pub(crate) struct Pipelines {
    vote: wgpu::ComputePipeline,
    peaks: wgpu::ComputePipeline,
    radius: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let vote = include_str!("../../shaders/detect/circles_vote.wgsl");
        let peaks = include_str!("../../shaders/detect/circles_peaks.wgsl");
        let radius = include_str!("../../shaders/detect/circles_radius.wgsl");
        Self {
            vote: compile(device, "oxipix circles vote", vote),
            peaks: compile(device, "oxipix circles peaks", peaks),
            radius: compile(device, "oxipix circles radius", radius),
        }
    }
}

/// Bytes of the count and `entries` candidates.
fn list_len(entries: u32) -> u64 {
    4 + 4 * ENTRY * u64::from(entries)
}

/// `oxipix_imgproc::hough::hough_circles` of a [`GpuChannels::Gray`] image, blocking the thread: the circles of the
/// CPU, in its order, without reading the picture back. Not available on `wasm32`.
///
/// The edges are the CPU's `canny::canny` (a [`GaussianBlur`] of sigma 1.4 and a [`Canny`]) and the gradient
/// directions come from a blur of sigma 2, both as chain operations that never leave the device. The votes are
/// counted with atomic adds; a vote lands in the cell the CPU chooses unless the device rounds the direction or the
/// position differently in the last bit, which moves at most that one vote.
///
/// # Panics
///
/// Panics when `min_radius` is 0 or larger than `max_radius`, as the CPU does.
///
/// # Errors
///
/// [`GpuError`] for an image of another context or with another layout, a `max_radius` above 509, a picture or
/// list too large for the device, and failures of the device.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GpuContext, hough_circles};
/// use oxipix_imgproc::hough::CircleParams;
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let flat = image::GrayImage::new(64, 48);
/// let params = CircleParams { min_radius: 5, max_radius: 20, min_distance: 10.0, canny_high: 150.0, votes: 25 };
/// assert!(hough_circles(ctx, &ctx.upload(&flat)?, &params)?.is_empty());
/// # Ok(())
/// # }
/// ```
#[cfg(not(target_arch = "wasm32"))]
pub fn hough_circles(
    ctx: &GpuContext,
    source: &GpuImage,
    p: &CircleParams,
) -> Result<Vec<Circle>, GpuError> {
    pollster::block_on(hough_circles_async(ctx, source, p))
}

/// [`hough_circles`] without blocking the browser.
///
/// # Panics
///
/// As [`hough_circles`].
///
/// # Errors
///
/// As [`hough_circles`].
pub async fn hough_circles_async(
    ctx: &GpuContext,
    source: &GpuImage,
    p: &CircleParams,
) -> Result<Vec<Circle>, GpuError> {
    assert!(
        p.min_radius > 0 && p.min_radius <= p.max_radius,
        "need 0 < min_radius <= max_radius"
    );
    if !std::sync::Arc::ptr_eq(&ctx.gpu, source.gpu()) {
        return Err(GpuError::ForeignImage);
    }
    if source.channels() != GpuChannels::Gray {
        return Err(GpuError::UnsupportedChannels(source.channels()));
    }
    let (width, height) = (source.width(), source.height());
    if width < 3 || height < 3 {
        return Ok(Vec::new());
    }
    if p.max_radius > MAX_RADIUS {
        return Err(GpuError::TooLarge(u64::from(p.max_radius)));
    }
    let candidates = run(ctx, source, p).await?;
    Ok(choose(candidates, width, p))
}

/// The candidate centres as `(votes, y * width + x, radius or 0)`.
async fn run(
    ctx: &GpuContext,
    source: &GpuImage,
    p: &CircleParams,
) -> Result<Vec<(u32, u32, u32)>, GpuError> {
    let gpu = &ctx.gpu;
    let (width, height) = (source.width(), source.height());
    let cells = u64::from(width) * u64::from(height);
    // No two cells next to each other in a row are both peaks, and neither are two in a column.
    let capacity = width.div_ceil(2).saturating_mul(height.div_ceil(2));
    gpu.check_size((cells * 4).max(list_len(capacity)))?;
    gpu.check_grid((width, height), cells * 4)?;
    let edges = ctx
        .chain()
        .then(GaussianBlur::new(CANNY_SIGMA))
        .then(Canny {
            low: p.canny_high / 2.0,
            high: p.canny_high,
        })
        .run(source)?;
    let blurred = ctx
        .chain()
        .then(GaussianBlur::new(DIRECTION_SIGMA))
        .run(source)?;
    let pipelines = ctx.circles.get_or_init(|| Pipelines::new(&gpu.device));
    let words: [u32; 8] = [
        width,
        height,
        edges.words_per_row(),
        p.min_radius,
        p.max_radius,
        p.votes,
        capacity,
        0,
    ];
    let uniform = ctx.contents(bytemuck::cast_slice(&words), wgpu::BufferUsages::UNIFORM);
    let accumulator = gpu.storage(cells * 4);
    let list = gpu.storage(list_len(capacity));
    let mut encoder = gpu.encoder();
    encoder.clear_buffer(&accumulator, 0, None);
    encoder.clear_buffer(&list, 0, Some(4));
    let votes = [edges.buffer(), blurred.buffer(), &uniform, &accumulator];
    let grid = (edges.words_per_row(), height);
    ctx.record(&mut encoder, &pipelines.vote, &votes, grid);
    let search = [&*uniform, &accumulator, &list];
    ctx.record(&mut encoder, &pipelines.peaks, &search, (width, height));
    let bytes = gpu.read(encoder, &list, 4).await?;
    let count = word(&bytes).next().unwrap_or(0).min(capacity);
    if count == 0 {
        return Ok(Vec::new());
    }
    radii(ctx, &edges, &list, words, count).await
}

/// Finds the radius of each of the `count` candidates in `list` (one workgroup of 16 x 16 invocations each, in a
/// square-ish grid of workgroups) and reads the list back; `words` are the parameters of the passes.
async fn radii(
    ctx: &GpuContext,
    edges: &GpuImage,
    list: &wgpu::Buffer,
    mut words: [u32; 8],
    count: u32,
) -> Result<Vec<(u32, u32, u32)>, GpuError> {
    let gpu = &ctx.gpu;
    let groups = count.isqrt() + u32::from(count.isqrt().pow(2) < count);
    let rows = count.div_ceil(groups);
    gpu.check_grid((groups * 16, rows * 16), list_len(count))?;
    words[7] = groups;
    let uniform = ctx.contents(bytemuck::cast_slice(&words), wgpu::BufferUsages::UNIFORM);
    let mut encoder = gpu.encoder();
    let pipelines = ctx.circles.get().expect("compiled by the votes");
    let buffers = [edges.buffer(), &uniform, list];
    ctx.record(
        &mut encoder,
        &pipelines.radius,
        &buffers,
        (groups * 16, rows * 16),
    );
    let bytes = gpu.read(encoder, list, list_len(count)).await?;
    let mut entries = word(&bytes).skip(1);
    Ok((0..count)
        .filter_map(|_| Some((entries.next()?, entries.next()?, entries.next()?)))
        .collect())
}

fn word(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    let (words, _) = bytes.as_chunks::<4>();
    words.iter().map(|w| u32::from_le_bytes(*w))
}

/// The CPU's choice: strongest candidates first (then by row and column), skipping those without a radius and
/// those closer than `min_distance` to a circle already taken.
fn choose(mut candidates: Vec<(u32, u32, u32)>, width: u32, p: &CircleParams) -> Vec<Circle> {
    candidates.sort_unstable_by_key(|&(votes, at, _)| (Reverse(votes), at / width, at % width));
    let mut circles: Vec<Circle> = Vec::new();
    for (_, at, radius) in candidates {
        let (x, y) = ((at % width) as f32, (at / width) as f32);
        let apart = circles
            .iter()
            .all(|c| (c.x - x).hypot(c.y - y) >= p.min_distance);
        if radius > 0 && apart {
            circles.push(Circle {
                x,
                y,
                radius: radius as f32,
            });
        }
    }
    circles
}
