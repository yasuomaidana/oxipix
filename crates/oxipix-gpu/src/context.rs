//! The wgpu device with its compute pipelines compiled once, and the round-trip operations.

use std::sync::Arc;

use super::GpuChannels;
use super::op::sealed::{Kernel, KernelId, Step};
use super::op::{Convolve3x3, WarpPerspective, undistort_step};
use super::pool::{Gpu, PoolStats, PooledBuffer};
use super::run::WORKGROUP;
use super::shaders::{
    ADD_WEIGHTED_WGSL, BILATERAL_WGSL, CONVERT_SCALE_WGSL, CONVOLUTION_2D_WGSL,
    DISTANCE_COLUMNS_WGSL, DISTANCE_ROWS_WGSL, IN_RANGE_HSV_WGSL, MEDIAN_3X3_WGSL, MEDIAN_5X5_WGSL,
    PERSPECTIVE_WARP_WGSL, RECT_MORPH_WGSL, REMAP_WGSL, RESIZE_EXACT_WGSL, SUBTRACT_WGSL,
    UNDISTORT_WGSL, WARP_AFFINE_WGSL, WARP_HOMOGRAPHY_WGSL,
};

/// Failures from the GPU path. Callers using [`super::GpuImageExt`] never see these;
/// they trigger the CPU fallback.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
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
    /// The image was created by another context, and so lives on another device.
    #[error("the image belongs to another GPU context")]
    ForeignImage,
    /// The operation does not accept images of this channel layout.
    #[error("the operation does not accept {0:?} images")]
    UnsupportedChannels(GpuChannels),
    /// A submission or readback step failed.
    #[error("GPU execution failed: {0}")]
    Execution(String),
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
    warp_affine: wgpu::ComputePipeline,
    warp_homography: wgpu::ComputePipeline,
    remap: wgpu::ComputePipeline,
    undistort: wgpu::ComputePipeline,
    resize_exact: wgpu::ComputePipeline,
    #[cfg(feature = "imgproc")]
    resize_linear: wgpu::ComputePipeline,
    #[cfg(feature = "imgproc")]
    gaussian: wgpu::ComputePipeline,
    #[cfg(feature = "imgproc")]
    filter2d: wgpu::ComputePipeline,
    #[cfg(feature = "imgproc")]
    pyr_down: wgpu::ComputePipeline,
    #[cfg(feature = "imgproc")]
    laplacian: crate::ops::laplacian::Pipelines,
    convert_scale: wgpu::ComputePipeline,
    add_weighted: wgpu::ComputePipeline,
    morph: wgpu::ComputePipeline,
    subtract: wgpu::ComputePipeline,
    in_range_hsv: wgpu::ComputePipeline,
    /// The column and row passes of the distance transform.
    distance: [wgpu::ComputePipeline; 2],
    bilateral: wgpu::ComputePipeline,
    median: [wgpu::ComputePipeline; 2],
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) orb: std::sync::OnceLock<crate::orb::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) canny: std::sync::OnceLock<crate::ops::canny::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) sobel: std::sync::OnceLock<crate::ops::laplacian::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) equalize: std::sync::OnceLock<crate::ops::equalize::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) clahe: std::sync::OnceLock<crate::ops::clahe::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) threshold: std::sync::OnceLock<crate::ops::threshold::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) hough: std::sync::OnceLock<crate::ops::hough::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) circles: std::sync::OnceLock<crate::ops::circles::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) template: std::sync::OnceLock<crate::ops::template::Pipelines>,
    /// Compiled on first use.
    #[cfg(feature = "imgproc")]
    pub(crate) ssim: std::sync::OnceLock<wgpu::ComputePipeline>,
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

        let pipeline = |label: &str, src: &str| compile(&device, label, src);
        let convolve = pipeline("oxipix convolution 3x3", CONVOLUTION_2D_WGSL);
        let warp = pipeline("oxipix perspective warp", PERSPECTIVE_WARP_WGSL);
        let warp_affine = pipeline("oxipix affine warp", WARP_AFFINE_WGSL);
        let warp_homography = pipeline("oxipix homography warp", WARP_HOMOGRAPHY_WGSL);
        let remap = pipeline("oxipix remap", REMAP_WGSL);
        let undistort = pipeline("oxipix undistort", UNDISTORT_WGSL);
        let resize_exact = pipeline("oxipix exact resize", RESIZE_EXACT_WGSL);
        let convert_scale = pipeline("oxipix convert scale", CONVERT_SCALE_WGSL);
        let add_weighted = pipeline("oxipix add weighted", ADD_WEIGHTED_WGSL);

        #[cfg(feature = "imgproc")]
        let gaussian = pipeline("oxipix gaussian blur", crate::ops::gaussian::WGSL);
        let morph = pipeline("oxipix rectangular morphology", RECT_MORPH_WGSL);
        let subtract = pipeline("oxipix saturating subtraction", SUBTRACT_WGSL);
        let in_range_hsv = pipeline("oxipix HSV range", IN_RANGE_HSV_WGSL);

        let distance = [
            pipeline("oxipix distance columns", DISTANCE_COLUMNS_WGSL),
            pipeline("oxipix distance rows", DISTANCE_ROWS_WGSL),
        ];
        let bilateral = pipeline("oxipix bilateral", BILATERAL_WGSL);
        #[cfg(feature = "imgproc")]
        let filter2d = pipeline("oxipix filter2d", crate::ops::filter2d::WGSL);
        #[cfg(feature = "imgproc")]
        let pyr_down = pipeline("oxipix pyr down", crate::ops::pyr_down::WGSL);
        #[cfg(feature = "imgproc")]
        let resize_linear = pipeline("oxipix linear resize", crate::ops::resize::WGSL);
        let median = [
            pipeline("oxipix median 3x3", MEDIAN_3X3_WGSL),
            pipeline("oxipix median 5x5", MEDIAN_5X5_WGSL),
        ];

        Ok(Self {
            #[cfg(feature = "imgproc")]
            gaussian,
            #[cfg(feature = "imgproc")]
            filter2d,
            #[cfg(feature = "imgproc")]
            pyr_down,
            #[cfg(feature = "imgproc")]
            resize_linear,
            #[cfg(feature = "imgproc")]
            laplacian: crate::ops::laplacian::Pipelines::new(&device),
            gpu: Arc::new(Gpu::new(device, queue)),
            adapter_name,
            convolve,
            warp,
            warp_affine,
            warp_homography,
            remap,
            undistort,
            resize_exact,
            convert_scale,
            add_weighted,
            morph,
            subtract,
            in_range_hsv,
            distance,
            bilateral,
            median,
            #[cfg(feature = "imgproc")]
            orb: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            canny: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            sobel: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            equalize: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            clahe: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            hough: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            circles: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            template: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            threshold: std::sync::OnceLock::new(),
            #[cfg(feature = "imgproc")]
            ssim: std::sync::OnceLock::new(),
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
        let op = Convolve3x3 { kernel: *kernel };
        self.round_trip(rgba, &op.step(width, height), rgba.len() as u64)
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
        let op = WarpPerspective {
            inv_h: *inv_h,
            width: dst_w,
            height: dst_h,
        };
        self.round_trip(rgba, &op.step(src_w, src_h), rgba_len(dst_w, dst_h))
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
        let step = undistort_step(width, height, camera, coeffs);
        self.round_trip(rgba, &step, rgba.len() as u64)
    }

    /// A pooled buffer holding `contents`.
    fn init_buffer(&self, contents: &[u8], usage: wgpu::BufferUsages) -> PooledBuffer {
        let usage = usage | wgpu::BufferUsages::COPY_DST;
        let buffer = self.gpu.buffer(contents.len() as u64, usage);
        self.gpu.write(&buffer, contents);
        buffer
    }

    /// Binds the first of `read` (0), each uniform and table (`1..`), the rest of `read`, and `dst` (last), then
    /// records one compute pass.
    /// The returned buffers must live until the encoder is submitted.
    pub(crate) fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        step: &Step,
        read: &[&wgpu::Buffer],
        dst: &wgpu::Buffer,
    ) -> Vec<PooledBuffer> {
        #[cfg(feature = "imgproc")]
        match step.kernel {
            KernelId::Canny => {
                return crate::ops::canny::record(self, encoder, step, (read[0], dst));
            }
            KernelId::Equalize => {
                return crate::ops::equalize::record(self, encoder, step, (read[0], dst));
            }
            KernelId::Clahe => {
                return crate::ops::clahe::record(self, encoder, step, (read[0], dst));
            }
            KernelId::Threshold => {
                return crate::ops::threshold::record(self, encoder, step, (read[0], dst));
            }
            KernelId::Sobel { .. } => {
                return crate::ops::sobel::record(self, encoder, step, (read[0], dst));
            }
            _ => {}
        }
        let pipeline = self.pipeline_of(step.kernel);
        let bindings = [
            (&step.uniforms, wgpu::BufferUsages::UNIFORM),
            (&step.tables, wgpu::BufferUsages::STORAGE),
        ];
        let buffers: Vec<PooledBuffer> = bindings
            .into_iter()
            .flat_map(|(contents, usage)| contents.iter().map(move |bytes| (bytes, usage)))
            .map(|(bytes, usage)| self.init_buffer(bytes, usage))
            .collect();
        let resources = read[..1]
            .iter()
            .copied()
            .chain(buffers.iter().map(|b| &**b))
            .chain(read[1..].iter().copied())
            .chain(std::iter::once(dst));
        let resources: Vec<&wgpu::Buffer> = resources.collect();
        #[cfg(feature = "imgproc")]
        if matches!(step.kernel, KernelId::LaplacianNormalized) {
            self.record(encoder, &self.laplacian.measure, &resources, step.grid);
        }
        self.record(encoder, pipeline, &resources, step.grid);
        buffers
    }

    /// The pipeline of a kernel that records one pass of its own.
    fn pipeline_of(&self, kernel: KernelId) -> &wgpu::ComputePipeline {
        match kernel {
            #[cfg(feature = "imgproc")]
            KernelId::Canny
            | KernelId::Clahe
            | KernelId::Equalize
            | KernelId::Threshold
            | KernelId::Sobel { .. } => {
                unreachable!("these kernels record their own passes")
            }
            KernelId::Convolve3x3
            | KernelId::Bilateral
            | KernelId::Median3x3
            | KernelId::Median5x5 => self.neighbourhood_pipeline_of(kernel),
            KernelId::WarpPerspective
            | KernelId::WarpAffine
            | KernelId::WarpHomography
            | KernelId::Remap
            | KernelId::Undistort
            | KernelId::ResizeExact
            | KernelId::DistanceColumns
            | KernelId::DistanceRows => self.geometry_pipeline_of(kernel),
            #[cfg(feature = "imgproc")]
            KernelId::GaussianBlur | KernelId::PyrDown | KernelId::ResizeLinear => {
                self.filter_pipeline(kernel)
            }
            #[cfg(feature = "imgproc")]
            KernelId::Filter2d => &self.filter2d,
            #[cfg(feature = "imgproc")]
            KernelId::LaplacianAbsolute | KernelId::LaplacianNormalized => &self.laplacian.write,
            KernelId::ConvertScale
            | KernelId::AddWeighted
            | KernelId::Morph
            | KernelId::InRangeHsv
            | KernelId::Subtract => self.pointwise_pipeline_of(kernel),
        }
    }

    /// The pipeline of a kernel that reads the neighbourhood of a pixel.
    fn neighbourhood_pipeline_of(&self, kernel: KernelId) -> &wgpu::ComputePipeline {
        match kernel {
            KernelId::Convolve3x3 => &self.convolve,
            KernelId::Bilateral => &self.bilateral,
            KernelId::Median3x3 => &self.median[0],
            _ => &self.median[1],
        }
    }

    /// The pipeline of a kernel that warps or resamples a picture, or measures distances in it.
    fn geometry_pipeline_of(&self, kernel: KernelId) -> &wgpu::ComputePipeline {
        match kernel {
            KernelId::WarpPerspective => &self.warp,
            KernelId::WarpAffine => &self.warp_affine,
            KernelId::WarpHomography => &self.warp_homography,
            KernelId::Remap => &self.remap,
            KernelId::Undistort => &self.undistort,
            KernelId::DistanceColumns => &self.distance[0],
            KernelId::DistanceRows => &self.distance[1],
            _ => &self.resize_exact,
        }
    }

    /// The pipeline of a kernel from the arithmetic, colour and rectangular-window families.
    fn pointwise_pipeline_of(&self, kernel: KernelId) -> &wgpu::ComputePipeline {
        match kernel {
            KernelId::ConvertScale => &self.convert_scale,
            KernelId::AddWeighted => &self.add_weighted,
            KernelId::Subtract => &self.subtract,
            KernelId::InRangeHsv => &self.in_range_hsv,
            _ => &self.morph,
        }
    }

    /// The pipeline of a filter of the `imgproc` feature that is not the Laplacian.
    #[cfg(feature = "imgproc")]
    fn filter_pipeline(&self, kernel: KernelId) -> &wgpu::ComputePipeline {
        match kernel {
            KernelId::PyrDown => &self.pyr_down,
            KernelId::ResizeLinear => &self.resize_linear,
            _ => &self.gaussian,
        }
    }

    /// Records one compute pass of `pipeline` with `buffers` bound from 0 on, `grid` invocations wide and high.
    pub(crate) fn record(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::ComputePipeline,
        buffers: &[&wgpu::Buffer],
        (x, y): (u32, u32),
    ) {
        let entries: Vec<wgpu::BindGroupEntry> = buffers
            .iter()
            .enumerate()
            .map(|(binding, buffer)| wgpu::BindGroupEntry {
                binding: binding as u32,
                resource: buffer.as_entire_binding(),
            })
            .collect();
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
        pass.dispatch_workgroups(x.div_ceil(WORKGROUP), y.div_ceil(WORKGROUP), 1);
    }

    /// A pooled buffer holding `contents`, for a module of the crate.
    #[cfg(feature = "imgproc")]
    pub(crate) fn contents(&self, contents: &[u8], usage: wgpu::BufferUsages) -> PooledBuffer {
        self.init_buffer(contents, usage)
    }

    /// Uploads `input`, runs one pass and reads `out_len` bytes back.
    fn round_trip(&self, input: &[u8], step: &Step, out_len: u64) -> Result<Vec<u8>, GpuError> {
        let in_len = input.len() as u64;
        self.gpu.check_size(in_len.max(out_len))?;
        self.gpu.check_grid(step.grid, out_len)?;
        let input_buf = self.gpu.storage(in_len);
        self.gpu.write(&input_buf, input);
        let output_buf = self.gpu.storage(out_len);
        let mut encoder = self.gpu.encoder();
        let _uniforms = self.dispatch(&mut encoder, step, &[&input_buf], &output_buf);
        self.gpu.read_blocking(encoder, &output_buf, out_len)
    }
}

/// The compute pipeline of a shader whose entry point is `main`.
pub(crate) fn compile(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ComputePipeline {
    compile_entry(device, label, source, "main")
}

/// [`compile`] for the entry point `entry`.
pub(crate) fn compile_entry(
    device: &wgpu::Device,
    label: &str,
    source: &str,
    entry: &str,
) -> wgpu::ComputePipeline {
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module: &module,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    })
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
    }

    #[test]
    fn the_pool_of_a_context_can_be_emptied() {
        let Ok(ctx) = GpuContext::new() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let pixels: Vec<u8> = (0..5 * 3 * 4).collect();
        let keep = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        assert_eq!(ctx.convolve3x3(&pixels, 5, 3, &keep).unwrap(), pixels);
        assert!(ctx.pool_stats().idle_buffers > 0);
        ctx.clear_pool();
        assert_eq!(ctx.pool_stats().idle_buffers, 0);
        assert!(!ctx.adapter_name().is_empty());
    }
}
