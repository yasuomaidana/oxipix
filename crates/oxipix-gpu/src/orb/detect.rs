//! One picture's trip through the device: pyramid and corners, then descriptors.

use oxipix_imgproc::features::Descriptor;
use oxipix_imgproc::orb::stages::{Candidate, Plan, Sampler, Shape};
use oxipix_imgproc::orb::{KeyPoint, OrbParams};

use super::stage::{Blur, Pipelines};
use crate::op::sealed::Kernel;
use crate::pool::PooledBuffer;
use crate::{GpuChannels, GpuContext, GpuError, GpuImage, ResizeExact};

/// The smallest side FAST can find a corner in.
const MIN_SIDE: u32 = 7;
/// Words of one corner record.
const RECORD: usize = 8;

/// The levels of one picture on the device.
pub(super) struct Run<'a> {
    ctx: &'a GpuContext,
    pipelines: &'a Pipelines,
    image: &'a GpuImage,
    plan: &'a Plan,
    params: &'a OrbParams,
    /// The pixels of each level that was resized; `None` for the input's level and for empty ones.
    resized: Vec<Option<GpuImage>>,
}

/// The corners found on one level.
struct Found {
    records: PooledBuffer,
    count: PooledBuffer,
    /// Buffers that must live until the submission.
    _held: [PooledBuffer; 3],
}

impl<'a> Run<'a> {
    pub(super) fn new(
        ctx: &'a GpuContext,
        image: &'a GpuImage,
        plan: &'a Plan,
        params: &'a OrbParams,
    ) -> Result<Self, GpuError> {
        let pipelines = ctx.orb.get_or_init(|| Pipelines::new(&ctx.gpu.device));
        let resized = plan
            .levels
            .iter()
            .enumerate()
            .map(|(i, level)| {
                (i != params.first_level as usize && level.width > 0)
                    .then(|| ctx.create_image(level.width, level.height, GpuChannels::Gray))
                    .transpose()
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            ctx,
            pipelines,
            image,
            plan,
            params,
            resized,
        })
    }

    /// The pixels of level `i`; `None` when it has none.
    fn level(&self, i: usize) -> Option<&GpuImage> {
        if i == self.params.first_level as usize {
            Some(self.image)
        } else {
            self.resized[i].as_ref()
        }
    }

    /// Records the resizes that build the pyramid.
    fn pyramid(&self, encoder: &mut wgpu::CommandEncoder) -> Vec<PooledBuffer> {
        let mut held = Vec::new();
        for (i, shape) in self.plan.levels.iter().enumerate() {
            let Some(target) = &self.resized[i] else {
                continue;
            };
            let source = shape.source.map_or(Some(self.image), |s| self.level(s));
            let source = source.expect("a level with pixels comes from one with pixels");
            let resize = ResizeExact {
                width: shape.width,
                height: shape.height,
            };
            let step = resize.step(source.width(), source.height());
            held.extend(
                self.ctx
                    .dispatch(encoder, &step, &[source.buffer()], target.buffer()),
            );
        }
        held
    }

    /// Records the corner search of one level.
    fn search(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        source: &GpuImage,
        half_widths: &wgpu::Buffer,
    ) -> Result<Found, GpuError> {
        let gpu = &self.ctx.gpu;
        let (w, h) = (source.width(), source.height());
        // Corners are never neighbours.
        let most = u64::from((w - 6).div_ceil(2)) * u64::from((h - 6).div_ceil(2));
        let len = most * (RECORD * 4) as u64;
        gpu.check_size(len)?;
        gpu.check_grid((w, h), len)?;
        let strengths = gpu.storage(GpuChannels::Gray.buffer_len(w, h));
        let records = gpu.storage(len);
        let count = gpu.storage(4);
        gpu.write(&count, &[0; 4]);
        let radius = self.plan.half_widths.len() as u32 - 1;
        let threshold = u32::from(self.params.fast_threshold);
        let uniform = |words: [u32; 4]| {
            self.ctx
                .contents(bytemuck::cast_slice(&words), wgpu::BufferUsages::UNIFORM)
        };
        let scan = uniform([w, h, threshold, 0]);
        let level = uniform([w, h, self.params.edge_threshold, radius]);
        let score = [source.buffer(), &scan, &strengths];
        let grid = (GpuChannels::Gray.words_per_row(w), h);
        self.ctx
            .record(encoder, &self.pipelines.score, &score, grid);
        let corners = [
            source.buffer(),
            &strengths,
            &level,
            half_widths,
            &records,
            &count,
        ];
        self.ctx
            .record(encoder, &self.pipelines.corners, &corners, (w, h));
        Ok(Found {
            records,
            count,
            _held: [strengths, scan, level],
        })
    }

    /// The corners of every level with their sums.
    pub(super) async fn candidates(&self) -> Result<Vec<Vec<Candidate>>, GpuError> {
        let gpu = &self.ctx.gpu;
        let mut encoder = gpu.encoder();
        let _pyramid = self.pyramid(&mut encoder);
        let half_widths = self.ctx.contents(
            bytemuck::cast_slice(&self.plan.half_widths),
            wgpu::BufferUsages::STORAGE,
        );
        let levels = self.plan.levels.len();
        let counts = gpu.storage(4 * levels as u64);
        gpu.write(&counts, &vec![0u8; 4 * levels]);
        let mut found = Vec::with_capacity(levels);
        for i in 0..levels {
            let searched = self
                .level(i)
                .filter(|l| l.width().min(l.height()) >= MIN_SIDE)
                .map(|source| self.search(&mut encoder, source, &half_widths))
                .transpose()?;
            if let Some(f) = &searched {
                encoder.copy_buffer_to_buffer(&f.count, 0, &counts, 4 * i as u64, 4);
            }
            found.push(searched);
        }
        let counts = gpu.read(encoder, &counts, 4 * levels as u64).await?;
        let counts: Vec<usize> = bytemuck::pod_collect_to_vec::<u8, u32>(&counts)
            .into_iter()
            .map(|n| n as usize)
            .collect();
        self.records(&found, &counts).await
    }

    /// Reads back the `counts` records of every level in one go.
    async fn records(
        &self,
        found: &[Option<Found>],
        counts: &[usize],
    ) -> Result<Vec<Vec<Candidate>>, GpuError> {
        let gpu = &self.ctx.gpu;
        let bytes = |n: usize| (n * RECORD * 4) as u64;
        let total = bytes(counts.iter().sum());
        let mut words = Vec::new();
        if total > 0 {
            let gathered = gpu.storage(total);
            let mut encoder = gpu.encoder();
            let mut at = 0;
            for (f, &n) in found.iter().zip(counts) {
                if let Some(f) = f.as_ref().filter(|_| n > 0) {
                    encoder.copy_buffer_to_buffer(&f.records, 0, &gathered, at, bytes(n));
                    at += bytes(n);
                }
            }
            let read = gpu.read(encoder, &gathered, total).await?;
            words = bytemuck::pod_collect_to_vec::<u8, u32>(&read);
        }
        let mut records = words.as_chunks::<RECORD>().0.iter();
        Ok(counts
            .iter()
            .map(|&n| records.by_ref().take(n).map(candidate).collect())
            .collect())
    }

    /// The descriptors of `keypoints`, which are grouped by octave.
    pub(super) async fn describe(
        &self,
        keypoints: &[KeyPoint],
        blur: Blur,
    ) -> Result<Vec<Descriptor>, GpuError> {
        if keypoints.is_empty() {
            return Ok(Vec::new());
        }
        let gpu = &self.ctx.gpu;
        let total = 32 * keypoints.len() as u64;
        let gathered = gpu.storage(total);
        let mut encoder = gpu.encoder();
        let sampler = Sampler::new(self.params);
        let mut held = Vec::new();
        let mut at = 0;
        for group in keypoints.chunk_by(|a, b| a.octave == b.octave) {
            let octave = group[0].octave as usize;
            let shape = &self.plan.levels[octave];
            let level = self.level(octave).expect("a keypoint's level has pixels");
            let buffers = self.sampled(&sampler, group, shape, blur)?;
            let out = gpu.storage(32 * group.len() as u64);
            let bound = [level.buffer(), &buffers[0], &buffers[1], &buffers[2], &out];
            let grid = (8, group.len() as u32);
            gpu.check_grid(grid, 32 * group.len() as u64)?;
            self.ctx
                .record(&mut encoder, &self.pipelines.brief, &bound, grid);
            encoder.copy_buffer_to_buffer(&out, 0, &gathered, at, 32 * group.len() as u64);
            at += 32 * group.len() as u64;
            held.extend(buffers);
            held.push(out);
        }
        let read = gpu.read(encoder, &gathered, total).await?;
        let words: Vec<u32> = bytemuck::pod_collect_to_vec(&read);
        Ok(words.as_chunks::<8>().0.iter().map(descriptor).collect())
    }

    /// The uniform, the centres and the offsets of the keypoints of one level.
    fn sampled(
        &self,
        sampler: &Sampler,
        group: &[KeyPoint],
        shape: &Shape,
        blur: Blur,
    ) -> Result<[PooledBuffer; 3], GpuError> {
        let mut centres = Vec::with_capacity(group.len());
        let mut offsets = vec![0u32; 512 * group.len()];
        for (k, out) in group.iter().zip(offsets.as_chunks_mut::<512>().0) {
            let (x, y) = sampler.sample(k, shape.scale, out);
            centres.push([x, y]);
        }
        let offsets: &[u8] = bytemuck::cast_slice(&offsets);
        self.ctx.gpu.check_size(offsets.len() as u64)?;
        let uniform = blur.uniform((shape.width, shape.height));
        let buffer = |bytes: &[u8], usage| self.ctx.contents(bytes, usage);
        Ok([
            buffer(bytemuck::cast_slice(&uniform), wgpu::BufferUsages::UNIFORM),
            buffer(bytemuck::cast_slice(&centres), wgpu::BufferUsages::STORAGE),
            buffer(offsets, wgpu::BufferUsages::STORAGE),
        ])
    }
}

fn candidate(r: &[u32; RECORD]) -> Candidate {
    let signed = |i: usize| r[i] as i32;
    Candidate {
        x: r[0],
        y: r[1],
        score: r[2],
        sums: (signed(3), signed(4), signed(5)),
        moments: (signed(6), signed(7)),
    }
}

/// The four words of a descriptor from the eight the shader writes.
fn descriptor(words: &[u32; 8]) -> Descriptor {
    std::array::from_fn(|i| u64::from(words[2 * i]) | u64::from(words[2 * i + 1]) << 32)
}
