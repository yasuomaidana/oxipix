//! The standard line transform of a resident edge picture.
//!
//! Its result is a list, so it is not a [`GpuOp`](crate::GpuOp): it ends a chain, as
//! [`orb`](crate::orb) does. The votes and the peaks stay on the device, and only the list of peaks is read back.

use std::cmp::Reverse;

use crate::context::{GpuContext, compile};
use crate::{GpuChannels, GpuError, GpuImage};
use oxipix_imgproc::hough::{column_term, whole_angles};

const ANGLES: u32 = 180;
/// Peaks read back with the count. A picture with more costs a second readback.
const FIRST_READ: u32 = 4096;

/// The two passes, in the order they run.
pub(crate) struct Pipelines {
    vote: wgpu::ComputePipeline,
    peaks: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        let vote = include_str!("../../shaders/detect/hough_vote.wgsl");
        let peaks = include_str!("../../shaders/detect/hough_peaks.wgsl");
        Self {
            vote: compile(device, "oxipix hough vote", vote),
            peaks: compile(device, "oxipix hough peaks", peaks),
        }
    }
}

/// The sizes of the accumulator and of the list of peaks for one picture.
#[derive(Clone, Copy)]
struct Shape {
    width: u32,
    height: u32,
    rho_count: u32,
    /// Peaks the list can hold: no two cells next to each other in a row are both peaks.
    capacity: u32,
}

impl Shape {
    fn of(width: u32, height: u32) -> Self {
        let rho_count = width
            .saturating_add(height)
            .saturating_mul(2)
            .saturating_add(1);
        Self {
            width,
            height,
            rho_count,
            capacity: rho_count.div_ceil(2).saturating_mul(ANGLES),
        }
    }

    fn accumulator_len(self) -> u64 {
        (u64::from(ANGLES) + 2) * (u64::from(self.rho_count) + 2) * 4
    }

    /// Bytes of the count and the first `peaks` entries.
    fn list_len(peaks: u32) -> u64 {
        4 + 8 * u64::from(peaks)
    }
}

/// Bits after the point of a term: 43 hold every digit of the products of whole numbers and the 180 cosines.
/// That leaves 19 bits and the sign before the point, enough for the sides of any picture that the default limit on
/// workgroups admits.
const FRACTION: i32 = 44;

/// One term of `x * cos + y * sin`: a function of the position and of the sine and cosine of the angle.
type Term = fn(f32, (f32, f32)) -> f64;

/// The term for every position below `len` and every angle, as low and high word of a fixed-point number.
fn terms(len: u32, term: Term) -> Vec<[u32; 2]> {
    let angles = whole_angles();
    let fixed = |v: f64| (v * 2f64.powi(FRACTION)) as i64;
    let words = |v: i64| [v as u32, (v >> 32) as u32];
    (0..len)
        .flat_map(|p| angles.iter().map(move |&a| words(fixed(term(p as f32, a)))))
        .collect()
}

/// `oxipix_imgproc::hough::hough_lines` of a [`GpuChannels::Gray`] image, blocking the thread: the same lines
/// `(rho, theta)`, bit for bit and in the same order, without reading the picture back. Not available on
/// `wasm32`: use [`hough_lines_async`] there.
///
/// # Errors
///
/// [`GpuError`] for an image of another context or with another layout, a picture too large for the device, and
/// failures of the device.
///
/// # Examples
///
/// The edges of a chain of [`GaussianBlur`](crate::GaussianBlur) and [`Canny`](crate::Canny) need no readback
/// before the transform:
///
/// ```
/// use oxipix_gpu::{Canny, GaussianBlur, GpuContext, hough_lines};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let chain = ctx.chain().then(GaussianBlur::new(1.4)).then(Canny { low: 50.0, high: 150.0 });
/// let edges = chain.run(&ctx.upload(&page)?)?;
/// assert!(hough_lines(ctx, &edges, 100)?.is_empty());
/// # Ok(())
/// # }
/// ```
#[cfg(not(target_arch = "wasm32"))]
pub fn hough_lines(
    ctx: &GpuContext,
    edges: &GpuImage,
    threshold: u32,
) -> Result<Vec<(f32, f32)>, GpuError> {
    pollster::block_on(hough_lines_async(ctx, edges, threshold))
}

/// [`hough_lines`] without blocking the browser.
///
/// # Errors
///
/// As [`hough_lines`].
pub async fn hough_lines_async(
    ctx: &GpuContext,
    edges: &GpuImage,
    threshold: u32,
) -> Result<Vec<(f32, f32)>, GpuError> {
    if !std::sync::Arc::ptr_eq(&ctx.gpu, edges.gpu()) {
        return Err(GpuError::ForeignImage);
    }
    if edges.channels() != GpuChannels::Gray {
        return Err(GpuError::UnsupportedChannels(edges.channels()));
    }
    if edges.width() == 0 || edges.height() == 0 {
        return Ok(Vec::new());
    }
    let shape = Shape::of(edges.width(), edges.height());
    let peaks = run(ctx, edges, shape, threshold).await?;
    Ok(lines(peaks, shape.rho_count))
}

/// Records both passes, submits them and reads the peaks back as `(votes, rho index * 180 + angle)`.
async fn run(
    ctx: &GpuContext,
    edges: &GpuImage,
    shape: Shape,
    threshold: u32,
) -> Result<Vec<(u32, u32)>, GpuError> {
    let gpu = &ctx.gpu;
    let full = Shape::list_len(shape.capacity);
    let words = edges.words_per_row();
    gpu.check_size(shape.accumulator_len().max(full))?;
    gpu.check_size(u64::from(shape.width.max(shape.height)) * u64::from(ANGLES) * 8)?;
    gpu.check_grid((shape.rho_count, ANGLES), full)?;
    let pipelines = ctx.hough.get_or_init(|| Pipelines::new(&gpu.device));
    let params: [u32; 8] = [
        shape.width,
        shape.height,
        words,
        shape.rho_count,
        threshold,
        shape.capacity,
        0,
        0,
    ];
    let params = ctx.contents(bytemuck::cast_slice(&params), wgpu::BufferUsages::UNIFORM);
    let table = |len, term| {
        let terms = terms(len, term);
        ctx.contents(bytemuck::cast_slice(&terms), wgpu::BufferUsages::STORAGE)
    };
    let columns = table(shape.width, |x, (_, cos)| column_term(x, cos));
    let rows = table(shape.height, |y, (sin, _)| f64::from(y * sin));
    let accumulator = gpu.storage(shape.accumulator_len());
    let list = gpu.storage(full);
    let mut encoder = gpu.encoder();
    encoder.clear_buffer(&accumulator, 0, None);
    encoder.clear_buffer(&list, 0, Some(4));
    let votes = [edges.buffer(), &params, &columns, &rows, &accumulator];
    ctx.record(&mut encoder, &pipelines.vote, &votes, (words, shape.height));
    let grid = (shape.rho_count, ANGLES);
    let search = [&*params, &accumulator, &list];
    ctx.record(&mut encoder, &pipelines.peaks, &search, grid);

    let first = FIRST_READ.min(shape.capacity);
    let mut bytes = gpu.read(encoder, &list, Shape::list_len(first)).await?;
    let count = word(&bytes).next().unwrap_or(0).min(shape.capacity);
    if count > first {
        bytes = gpu
            .read(gpu.encoder(), &list, Shape::list_len(count))
            .await?;
    }
    let mut entries = word(&bytes).skip(1);
    Ok((0..count)
        .filter_map(|_| Some((entries.next()?, entries.next()?)))
        .collect())
}

fn word(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ {
    let (words, _) = bytes.as_chunks::<4>();
    words.iter().map(|w| u32::from_le_bytes(*w))
}

/// Orders the peaks as the CPU does (most votes, then smallest angle, then smallest rho) and names their lines.
fn lines(mut peaks: Vec<(u32, u32)>, rho_count: u32) -> Vec<(f32, f32)> {
    peaks.sort_unstable_by_key(|&(votes, at)| (Reverse(votes), at % ANGLES, at));
    let half = (rho_count - 1) / 2;
    peaks
        .into_iter()
        .map(|(_, at)| {
            let rho = (at / ANGLES) as f32 - half as f32;
            (rho, ((at % ANGLES) as f32).to_radians())
        })
        .collect()
}
