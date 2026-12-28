//! Contrast limited adaptive histogram equalisation of resident grey pictures.
//!
//! Three passes on the device (count, tables, apply) over 1 KiB of scratch for each tile, so the picture never
//! leaves it. What the CPU computes in `f32` and does not depend on the picture is computed here, in the same
//! way, and uploaded.

use crate::GpuChannels;
use crate::context::{GpuContext, compile_entry};
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use crate::pool::PooledBuffer;
use image::GrayImage;
use oxipix_imgproc::clahe::clahe;

/// WGSL source of the three passes.
const WGSL: &str = include_str!("../../shaders/filter/clahe.wgsl");

/// Grey levels.
const BINS: u32 = 256;

/// Contrast limited adaptive histogram equalisation (`cv::createCLAHE`) of a grey picture as a grey picture,
/// equal to the CPU [`clahe`] on every byte (checked on Metal).
///
/// The histograms, the tables and the blend run on the device, so the picture stays resident for the next
/// operation. Gray only. The tables take 1 KiB for each tile; a grid too large for the device is
/// [`GpuError::TooLarge`](crate::GpuError::TooLarge).
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{Clahe, GaussianBlur, GpuContext};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let out = ctx
///     .chain()
///     .then(GaussianBlur::new(1.0))
///     .then(Clahe { clip_limit: 2.0, tiles: (8, 8) })
///     .run(&ctx.upload(&page)?)?;
/// assert_eq!((out.width(), out.height()), (64, 48));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clahe {
    /// Caps each histogram bin at `clip_limit * tile_area / 256` pixels (at least one); zero or less turns
    /// clipping off.
    pub clip_limit: f32,
    /// The grid as `(columns, rows)`, limited to the picture's size.
    pub tiles: (u32, u32),
}

/// How a picture is cut into tiles, as the CPU cuts it.
#[derive(Clone, Copy)]
struct Grid {
    tiles: (u32, u32),
    size: (u32, u32),
}

impl Grid {
    fn new(width: u32, height: u32, (tx, ty): (u32, u32)) -> Self {
        let tiles = (tx.clamp(1, width), ty.clamp(1, height));
        let size = (width.div_ceil(tiles.0), height.div_ceil(tiles.1));
        Self { tiles, size }
    }

    fn area(self) -> u32 {
        self.size.0.saturating_mul(self.size.1)
    }

    /// Pixels a bin may hold; 0 for no clipping.
    fn limit(self, clip_limit: f32) -> u32 {
        if clip_limit > 0.0 {
            ((clip_limit * self.area() as f32 / BINS as f32) as u32).max(1)
        } else {
            0
        }
    }

    /// For every table entry `v` from 1 to 255, the smallest cumulative count whose entry is at least `v`; one
    /// more than the area when there is none.
    fn thresholds(self) -> impl Iterator<Item = u32> {
        let area = self.area();
        let scale = (BINS - 1) as f32 / area as f32;
        let entry = move |count: u32| (count as f32 * scale + 0.5) as u8;
        (1..=u8::MAX).map(move |v| {
            let (mut low, mut high) = (0, area.saturating_add(1));
            while low < high {
                let middle = low + (high - low) / 2;
                if entry(middle) < v {
                    low = middle + 1;
                } else {
                    high = middle;
                }
            }
            low
        })
    }
}

/// For every position along an axis of `n` pixels cut into tiles of `size`: the number of tile centres at or
/// before it, and the bits of the weights of the tiles before and after it.
fn blend_axis(n: u32, size: u32) -> impl Iterator<Item = [u32; 3]> {
    (0..n).map(move |i| {
        let at = i as f32 / size as f32 - 0.5;
        let first = at.floor();
        let after = at - first;
        [
            (first + 1.0) as u32,
            (1.0 - after).to_bits(),
            after.to_bits(),
        ]
    })
}

impl Kernel for Clahe {
    fn step(&self, width: u32, height: u32) -> Step {
        let grid = Grid::new(width, height, self.tiles);
        let ((tx, ty), (tw, th)) = (grid.tiles, grid.size);
        let words = GpuChannels::Gray.words_per_row(width);
        let limit = grid.limit(self.clip_limit);
        let params = [width, height, words, limit, tx, ty, tw, th, 0, 0, 0, 0];
        let mut host: Vec<u32> = grid.thresholds().collect();
        host.extend(blend_axis(width, tw).flatten());
        host.extend(blend_axis(height, th).flatten());
        Step {
            kernel: KernelId::Clahe,
            uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
            tables: vec![bytemuck::cast_slice(&host).to_vec()],
            // The widest pass: the padded picture in fours across, all its rows.
            grid: ((tx * tw).div_ceil(4), ty * th),
        }
    }

    fn scratch_len(&self, width: u32, height: u32) -> u64 {
        let (tx, ty) = Grid::new(width, height, self.tiles).tiles;
        (u64::from(tx) * u64::from(ty)).saturating_mul(u64::from(BINS) * 4)
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let picture =
            GrayImage::from_raw(width, height, pixels.to_vec()).expect("buffer matches dimensions");
        clahe(&picture, self.clip_limit, self.tiles).into_raw()
    }
}

impl GpuOp for Clahe {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Gray).then_some(input)
    }
}

/// The three passes, in the order they run.
pub(crate) struct Pipelines([wgpu::ComputePipeline; 3]);

impl Pipelines {
    fn new(device: &wgpu::Device) -> Self {
        Self(
            ["count", "tables", "apply"]
                .map(|entry| compile_entry(device, "oxipix clahe", WGSL, entry)),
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
        .clahe
        .get_or_init(|| Pipelines::new(&context.gpu.device));
    let params: &[u32] = bytemuck::cast_slice(&step.uniforms[0]);
    let &[_, height, words, _, tx, ty, ..] = params else {
        unreachable!("the step of a CLAHE has 12 parameters");
    };
    let uniform = context.contents(&step.uniforms[0], wgpu::BufferUsages::UNIFORM);
    let host = context.contents(&step.tables[0], wgpu::BufferUsages::STORAGE);
    let hist = context
        .gpu
        .storage(u64::from(tx) * u64::from(ty) * u64::from(BINS) * 4);
    encoder.clear_buffer(&hist, 0, None);
    let buffers: [&wgpu::Buffer; 5] = [src, &uniform, &host, &hist, dst];
    let grids = [step.grid, (tx, ty), (words, height)];
    for (pipeline, grid) in pipelines.0.iter().zip(grids) {
        context.record(encoder, pipeline, &buffers, grid);
    }
    vec![uniform, host, hist]
}
