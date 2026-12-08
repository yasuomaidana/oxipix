//! The wgpu device with its compute pipelines compiled once, and the round-trip operations.

use std::sync::Arc;

use super::pool::{Gpu, PoolStats, PooledBuffer};
use super::run::WORKGROUP;
use super::shaders::{CONVOLUTION_2D_WGSL, PERSPECTIVE_WARP_WGSL, UNDISTORT_WGSL};

/// Failures from the GPU path. Callers using [`super::GpuImageExt`] never see these;
/// they trigger the CPU fallback.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    /// No usable adapter or device could be created.
    #[error("no usable GPU adapter: {0}")]
    Unavailable(String),
    /// The image has a zero dimension or its buffer does not match its dimensions.
    #[error("invalid dimensions or buffer length ({width}x{height}, {len} bytes)")]
    InvalidInput {
        /// Image width.
        width: u32,
        /// Image height.
        height: u32,
        /// Provided buffer length.
        len: usize,
    },
    /// The buffer exceeds what the device can bind, or the grid what it can dispatch.
    #[error("buffer of {0} bytes exceeds the device storage binding limit")]
    TooLarge(u64),
    /// A submission or readback step failed.
    #[error("GPU execution failed: {0}")]
    Execution(String),
}

/// One step of [`GpuContext::chain`] (experimental).
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub enum ChainOp {
    /// 3x3 convolution with the given row-major kernel.
    Convolve([f32; 9]),
    /// Perspective warp with the given destination-to-source matrix, into a picture of the same size.
    Warp([f32; 9]),
}

/// A wgpu device, queue, the compiled compute pipelines and a pool of reusable buffers.
///
/// Buffers are pooled by size and usage, so repeating an operation on pictures of the same size creates no new
/// buffer (see [`GpuContext::pool_stats`]).
pub struct GpuContext {
    pub(crate) gpu: Arc<Gpu>,
    adapter_name: String,
    convolve: wgpu::ComputePipeline,
    warp: wgpu::ComputePipeline,
    undistort: wgpu::ComputePipeline,
}

#[cfg(not(target_arch = "wasm32"))]
static GLOBAL: std::sync::OnceLock<Option<GpuContext>> = std::sync::OnceLock::new();

impl GpuContext {
    /// The shared context, created on first use. `None` when no adapter is available, and always on `wasm32`,
    /// where a context cannot be created by blocking: use [`GpuContext::new_async`] there.
    pub fn global() -> Option<&'static GpuContext> {
        #[cfg(not(target_arch = "wasm32"))]
        {
            GLOBAL.get_or_init(|| Self::new().ok()).as_ref()
        }
        #[cfg(target_arch = "wasm32")]
        {
            None
        }
    }

    /// Creates a fresh context, blocking on [`GpuContext::new_async`]. Prefer [`GpuContext::global`], which
    /// compiles pipelines once. Not available on `wasm32`, where the browser cannot block.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new() -> Result<Self, GpuError> {
        pollster::block_on(Self::new_async())
    }

    /// Creates a fresh context without blocking the calling thread.
    ///
    /// # Errors
    ///
    /// [`GpuError::Unavailable`] when there is no adapter or the device cannot be created.
    pub async fn new_async() -> Result<Self, GpuError> {
        let instance = wgpu::Instance::default();
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .map_err(|e| GpuError::Unavailable(format!("{e:?}")))?;
        let adapter_name = adapter.get_info().name;
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor::default())
            .await
            .map_err(|e| GpuError::Unavailable(format!("{e:?}")))?;

        let pipeline = |label: &str, src: &str| {
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        let convolve = pipeline("oxipix convolution 3x3", CONVOLUTION_2D_WGSL);
        let warp = pipeline("oxipix perspective warp", PERSPECTIVE_WARP_WGSL);
        let undistort = pipeline("oxipix undistort", UNDISTORT_WGSL);

        Ok(Self {
            gpu: Arc::new(Gpu::new(device, queue)),
            adapter_name,
            convolve,
            warp,
            undistort,
        })
    }

    /// Name reported by the selected adapter.
    #[must_use]
    pub fn adapter_name(&self) -> &str {
        &self.adapter_name
    }

    /// Counters of the buffer pool.
    #[must_use]
    pub fn pool_stats(&self) -> PoolStats {
        self.gpu.stats()
    }

    /// Releases every idle buffer of the pool. Buffers in use are not affected.
    pub fn clear_pool(&self) {
        self.gpu.clear();
    }

    /// 3x3 convolution of an RGBA8 buffer (alpha copied through).
    pub fn convolve3x3(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        kernel: &[f32; 9],
    ) -> Result<Vec<u8>, GpuError> {
        check(rgba, width, height)?;
        let k = convolve_kernel_uniform(kernel);
        let dims = [width, height, 0u32, 0u32];
        let out_len = rgba.len() as u64;
        self.run(
            &self.convolve,
            rgba,
            &[bytemuck::cast_slice(&k), bytemuck::cast_slice(&dims)],
            out_len,
            (width, height),
        )
    }

    /// Bilinear perspective warp. `inv_h` maps destination to source pixel coordinates
    /// (row-major 3x3). Samples outside the source are white.
    pub fn warp_perspective(
        &self,
        rgba: &[u8],
        src_w: u32,
        src_h: u32,
        dst_w: u32,
        dst_h: u32,
        inv_h: &[f32; 9],
    ) -> Result<Vec<u8>, GpuError> {
        check(rgba, src_w, src_h)?;
        if dst_w == 0 || dst_h == 0 {
            return Err(GpuError::InvalidInput {
                width: dst_w,
                height: dst_h,
                len: 0,
            });
        }
        let u = warp_uniform((src_w, src_h), (dst_w, dst_h), inv_h);
        let out_len = rgba_len(dst_w, dst_h);
        self.run(
            &self.warp,
            rgba,
            &[bytemuck::cast_slice(&u)],
            out_len,
            (dst_w, dst_h),
        )
    }

    /// Removes lens distortion from an RGBA8 buffer. `camera` is `[fx, fy, cx, cy]` and `coeffs` is
    /// `[k1, k2, p1, p2, k3]`; samples outside the source are transparent black.
    pub fn undistort(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        camera: &[f32; 4],
        coeffs: &[f32; 5],
    ) -> Result<Vec<u8>, GpuError> {
        check(rgba, width, height)?;
        let (c, d) = (camera.map(f32::to_bits), coeffs.map(f32::to_bits));
        let u: [u32; 16] = [
            width, height, 0, 0, c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3], d[4], 0, 0, 0,
        ];
        let out_len = rgba.len() as u64;
        self.run(
            &self.undistort,
            rgba,
            &[bytemuck::cast_slice(&u)],
            out_len,
            (width, height),
        )
    }

    /// A pooled buffer holding `contents`.
    fn init_buffer(&self, contents: &[u8], usage: wgpu::BufferUsages) -> PooledBuffer {
        let usage = usage | wgpu::BufferUsages::COPY_DST;
        let buffer = self.gpu.buffer(contents.len() as u64, usage);
        self.gpu.write(&buffer, contents);
        buffer
    }

    /// Binds `src` (0), each uniform (`1..`), and `dst` (`1 + uniforms.len()`), then dispatches one compute pass.
    /// The returned uniform buffers must live until the encoder is submitted.
    fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        (src, dst): (&wgpu::Buffer, &wgpu::Buffer),
        uniforms: &[&[u8]],
        grid: (u32, u32),
    ) -> Vec<PooledBuffer> {
        let uniform_bufs: Vec<PooledBuffer> = uniforms
            .iter()
            .map(|bytes| self.init_buffer(bytes, wgpu::BufferUsages::UNIFORM))
            .collect();
        let mut entries = Vec::with_capacity(2 + uniform_bufs.len());
        entries.push(wgpu::BindGroupEntry {
            binding: 0,
            resource: src.as_entire_binding(),
        });
        for (i, b) in uniform_bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + i as u32,
                resource: b.as_entire_binding(),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 1 + uniform_bufs.len() as u32,
            resource: dst.as_entire_binding(),
        });
        let bind_group = self
            .gpu
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("oxipix bind group"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: None,
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(grid.0.div_ceil(WORKGROUP), grid.1.div_ceil(WORKGROUP), 1);
        uniform_bufs
    }

    /// Binds `input` (binding 0), each uniform (bindings 1..), then the output storage buffer.
    fn run(
        &self,
        pipeline: &wgpu::ComputePipeline,
        input: &[u8],
        uniforms: &[&[u8]],
        out_len: u64,
        grid: (u32, u32),
    ) -> Result<Vec<u8>, GpuError> {
        let in_len = input.len() as u64;
        self.gpu.check_size(in_len.max(out_len))?;
        self.gpu.check_grid(grid, out_len)?;
        let input_buf = self.gpu.storage(in_len);
        self.gpu.write(&input_buf, input);
        let output_buf = self.gpu.storage(out_len);
        let mut encoder = self.gpu.encoder();
        let _uniforms = self.dispatch(
            &mut encoder,
            pipeline,
            (&input_buf, &output_buf),
            uniforms,
            grid,
        );
        self.gpu.read_blocking(encoder, &output_buf, out_len)
    }

    /// Experimental: runs `ops` one after the other on the GPU with one upload, one submission and one readback,
    /// ping-ponging between two buffers. Used by the `gpu_chain` example to measure resident chains; the chain
    /// builder of OXI-114 replaces it.
    #[doc(hidden)]
    pub fn chain(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        ops: &[ChainOp],
    ) -> Result<Vec<u8>, GpuError> {
        check(rgba, width, height)?;
        let len = rgba.len() as u64;
        self.gpu.check_size(len)?;
        self.gpu.check_grid((width, height), len)?;
        let buffers = [self.gpu.storage(len), self.gpu.storage(len)];
        self.gpu.write(&buffers[0], rgba);
        let mut encoder = self.gpu.encoder();
        // Uniform buffers stay out of the pool until the whole chain has been submitted.
        let mut held = Vec::new();
        for (i, op) in ops.iter().enumerate() {
            let pair = (&*buffers[i % 2], &*buffers[(i + 1) % 2]);
            held.extend(self.record_op(&mut encoder, op, pair, (width, height)));
        }
        self.gpu
            .read_blocking(encoder, &buffers[ops.len() % 2], len)
    }

    /// Records one chain step; the returned uniform buffers must live until the encoder is submitted.
    fn record_op(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        op: &ChainOp,
        buffers: (&wgpu::Buffer, &wgpu::Buffer),
        dims: (u32, u32),
    ) -> Vec<PooledBuffer> {
        match op {
            ChainOp::Convolve(k) => {
                let k = convolve_kernel_uniform(k);
                let d = [dims.0, dims.1, 0u32, 0u32];
                self.dispatch(
                    encoder,
                    &self.convolve,
                    buffers,
                    &[bytemuck::cast_slice(&k), bytemuck::cast_slice(&d)],
                    dims,
                )
            }
            ChainOp::Warp(h) => {
                let u = warp_uniform(dims, dims, h);
                self.dispatch(
                    encoder,
                    &self.warp,
                    buffers,
                    &[bytemuck::cast_slice(&u)],
                    dims,
                )
            }
        }
    }
}

fn convolve_kernel_uniform(kernel: &[f32; 9]) -> [f32; 12] {
    [
        kernel[0], kernel[1], kernel[2], 0.0, kernel[3], kernel[4], kernel[5], 0.0, kernel[6],
        kernel[7], kernel[8], 0.0,
    ]
}

fn warp_uniform(
    (src_w, src_h): (u32, u32),
    (dst_w, dst_h): (u32, u32),
    inv_h: &[f32; 9],
) -> [u32; 16] {
    let m = inv_h.map(f32::to_bits);
    [
        src_w, src_h, dst_w, dst_h, m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7], m[8], 0,
    ]
}

/// Bytes of a `width` x `height` RGBA8 picture, saturating instead of overflowing.
fn rgba_len(width: u32, height: u32) -> u64 {
    (u64::from(width) * u64::from(height)).saturating_mul(4)
}

fn check(rgba: &[u8], width: u32, height: u32) -> Result<(), GpuError> {
    if width == 0 || height == 0 || rgba.len() as u64 != rgba_len(width, height) {
        return Err(GpuError::InvalidInput {
            width,
            height,
            len: rgba.len(),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inputs_are_checked_against_their_dimensions() {
        assert_eq!(rgba_len(3, 2), 24);
        assert_eq!(rgba_len(u32::MAX, u32::MAX), u64::MAX);
        assert!(check(&[0; 24], 3, 2).is_ok());
        assert!(check(&[0; 23], 3, 2).is_err());
        assert!(check(&[], 0, 2).is_err());
        assert_eq!(convolve_kernel_uniform(&[1.0; 9])[3..5], [0.0, 1.0]);
    }

    #[test]
    fn a_chain_of_identities_returns_the_input_and_the_pool_can_be_emptied() {
        let Ok(ctx) = GpuContext::new() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let pixels: Vec<u8> = (0..5 * 3 * 4).collect();
        let keep = ChainOp::Convolve([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let stay = ChainOp::Warp([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let out = ctx.chain(&pixels, 5, 3, &[keep, stay, keep]).unwrap();
        assert_eq!(out, pixels);
        assert!(ctx.pool_stats().idle_buffers > 0);
        ctx.clear_pool();
        assert_eq!(ctx.pool_stats().idle_buffers, 0);
        assert!(!ctx.adapter_name().is_empty());
    }
}
