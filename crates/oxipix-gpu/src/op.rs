//! The operations a [`GpuChain`](super::GpuChain) can run, each with its CPU twin.

use super::{GpuChannels, GpuError, GpuImage, cpu};

/// What the chain needs from an operation, out of the public API so that [`GpuOp`] stays sealed.
pub(crate) mod sealed {
    use crate::{GpuChannels, GpuError, GpuImage};

    /// The compiled pipeline an operation dispatches.
    #[derive(Clone, Copy, Debug)]
    pub enum KernelId {
        Convolve3x3,
        WarpPerspective,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        WarpAffine,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        WarpHomography,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        Remap,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        Undistort,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        ResizeExact,
        #[cfg(feature = "imgproc")]
        ResizeLinear,
        #[cfg(feature = "imgproc")]
        GaussianBlur,
        #[cfg(feature = "imgproc")]
        Filter2d,
        #[cfg(feature = "imgproc")]
        PyrDown,
        #[cfg(feature = "imgproc")]
        Canny,
        #[cfg(feature = "imgproc")]
        Threshold,
        #[cfg(feature = "imgproc")]
        LaplacianAbsolute,
        #[cfg(feature = "imgproc")]
        Equalize,
        #[cfg(feature = "imgproc")]
        Clahe,
        /// Runs a measuring pass before the writing one.
        #[cfg(feature = "imgproc")]
        LaplacianNormalized,
        /// Records its own passes: a normalized picture is measured first.
        #[cfg(feature = "imgproc")]
        Sobel {
            normalized: bool,
        },
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        ConvertScale,
        #[cfg_attr(
            any(not(feature = "imgproc"), target_arch = "wasm32"),
            allow(dead_code)
        )]
        AddWeighted,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        Morph,
        /// `a - b` of two packed grey pictures, stopping at 0.
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        Subtract,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        InRangeHsv,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        DistanceColumns,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        DistanceRows,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        Bilateral,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        Median3x3,
        #[cfg_attr(not(feature = "imgproc"), allow(dead_code))]
        Median5x5,
    }

    /// One compute pass: the source at binding 0, then the uniforms, then the read-only tables, then the second
    /// picture of [`Kernel::second`] if there is one, then the destination.
    #[derive(Debug)]
    pub struct Step {
        pub kernel: KernelId,
        pub uniforms: Vec<Vec<u8>>,
        /// Read-only storage buffers, for data too large for a uniform.
        pub tables: Vec<Vec<u8>>,
        /// Invocations in x and y. Pixels for RGBA; a kernel on packed grey passes words per row.
        pub grid: (u32, u32),
    }

    /// A pass of an operation and the pictures it reads: 0 is the operation's input, `k` the result of its
    /// `k`-th pass. `source` is bound at 0 and `other`, when there is one, right before the destination.
    #[derive(Debug)]
    pub struct Pass {
        pub step: Step,
        pub source: usize,
        pub other: Option<usize>,
    }

    pub trait Kernel {
        /// The pass reading a `width` x `height` picture.
        fn step(&self, width: u32, height: u32) -> Step;

        /// [`Kernel::step`] for an operation whose pass depends on the layout of its input.
        fn step_for(&self, width: u32, height: u32, _: GpuChannels) -> Step {
            self.step(width, height)
        }

        /// Bytes of the scratch buffer the passes need besides the source and the result.
        fn scratch_len(&self, _: u32, _: u32) -> u64 {
            0
        }

        /// The passes that follow [`Kernel::step`], for operations of several passes; every picture has the
        /// shape of the result.
        fn then(&self, _width: u32, _height: u32) -> Vec<Pass> {
            Vec::new()
        }

        /// The CPU twin on a tightly packed, non-empty picture of a supported layout.
        fn cpu(&self, pixels: &[u8], width: u32, height: u32, channels: GpuChannels) -> Vec<u8>;

        /// A second picture the pass reads, of the context, size and layout of the first.
        fn second(&self) -> Option<&GpuImage> {
            None
        }

        /// [`Kernel::cpu`] for kernels whose twin can fail, as when it has to read [`Kernel::second`] back.
        fn try_cpu(
            &self,
            pixels: &[u8],
            width: u32,
            height: u32,
            channels: GpuChannels,
        ) -> Result<Vec<u8>, GpuError> {
            Ok(self.cpu(pixels, width, height, channels))
        }
    }
}

use sealed::{Kernel, KernelId, Step};

/// An operation on resident images. It declares the shape of its result, so it may change the size and the
/// channel layout. Sealed: implemented by the operations of this crate.
pub trait GpuOp: Kernel + Send + Sync {
    /// Size of the result for a `width` x `height` input; the input's size unless the operation says otherwise.
    fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        (width, height)
    }

    /// Layout of the result for an `input` layout; `None` when the operation does not accept that layout.
    /// RGBA to RGBA unless the operation says otherwise.
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Rgba).then_some(input)
    }

    /// The CPU twin of the GPU kernel. `pixels` are tightly packed rows (no padding); the result is too, with
    /// the shape given by [`GpuOp::output_size`] and [`GpuOp::output_channels`].
    ///
    /// # Errors
    ///
    /// [`GpuError::UnsupportedChannels`] for a layout the operation does not accept, and
    /// [`GpuError::InvalidInput`] for an empty picture or a buffer that does not match its dimensions.
    fn run_cpu(
        &self,
        pixels: &[u8],
        width: u32,
        height: u32,
        channels: GpuChannels,
    ) -> Result<Vec<u8>, GpuError> {
        if self.output_channels(channels).is_none() {
            return Err(GpuError::UnsupportedChannels(channels));
        }
        let len = (u64::from(width) * u64::from(height)).saturating_mul(channels.count().into());
        if len == 0 || len != pixels.len() as u64 {
            return Err(GpuError::InvalidInput {
                width,
                height,
                len: pixels.len(),
            });
        }
        check_second(self.second(), (width, height, channels))?;
        self.try_cpu(pixels, width, height, channels)
    }
}

/// Fails unless the second picture of an operation, if it has one, has the shape of the first.
pub(crate) fn check_second(
    second: Option<&GpuImage>,
    (width, height, channels): (u32, u32, GpuChannels),
) -> Result<(), GpuError> {
    let Some(second) = second else {
        return Ok(());
    };
    if second.channels() != channels {
        return Err(GpuError::UnsupportedChannels(second.channels()));
    }
    if (second.width(), second.height()) != (width, height) {
        return Err(GpuError::InvalidInput {
            width: second.width(),
            height: second.height(),
            len: second
                .channels()
                .buffer_len(second.width(), second.height()) as usize,
        });
    }
    Ok(())
}

/// 3x3 convolution over RGB with clamp-to-edge borders; alpha is copied through. RGBA only.
/// CPU twin: [`cpu::convolve3x3`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Convolve3x3 {
    /// Row-major 3x3 kernel.
    pub kernel: [f32; 9],
}

impl Kernel for Convolve3x3 {
    fn step(&self, width: u32, height: u32) -> Step {
        let k = &self.kernel;
        // Each row of the kernel is a `vec4` in the shader.
        let weights: [f32; 12] = [
            k[0], k[1], k[2], 0.0, k[3], k[4], k[5], 0.0, k[6], k[7], k[8], 0.0,
        ];
        let dims = [width, height, 0u32, 0u32];
        Step {
            kernel: KernelId::Convolve3x3,
            uniforms: vec![
                bytemuck::cast_slice(&weights).to_vec(),
                bytemuck::cast_slice(&dims).to_vec(),
            ],
            tables: Vec::new(),
            grid: (width, height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        cpu::convolve3x3(pixels, width, height, &self.kernel)
    }
}

impl GpuOp for Convolve3x3 {}

/// Bilinear perspective warp into a `width` x `height` picture; samples outside the source are white. RGBA only.
/// CPU twin: [`cpu::warp_perspective`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WarpPerspective {
    /// Row-major 3x3 matrix mapping destination pixel coordinates to source coordinates.
    pub inv_h: [f32; 9],
    /// Width of the result.
    pub width: u32,
    /// Height of the result.
    pub height: u32,
}

impl Kernel for WarpPerspective {
    fn step(&self, width: u32, height: u32) -> Step {
        let m = self.inv_h.map(f32::to_bits);
        let (dst_w, dst_h) = (self.width, self.height);
        let u: [u32; 16] = [
            width, height, dst_w, dst_h, m[0], m[1], m[2], 0, m[3], m[4], m[5], 0, m[6], m[7],
            m[8], 0,
        ];
        Step {
            kernel: KernelId::WarpPerspective,
            uniforms: vec![bytemuck::cast_slice(&u).to_vec()],
            tables: Vec::new(),
            grid: (dst_w, dst_h),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        cpu::warp_perspective(pixels, width, height, self.width, self.height, &self.inv_h)
    }
}

impl GpuOp for WarpPerspective {
    fn output_size(&self, _: u32, _: u32) -> (u32, u32) {
        (self.width, self.height)
    }
}

/// The undistortion pass; `camera` is `[fx, fy, cx, cy]` and `coeffs` is `[k1, k2, p1, p2, k3]`.
pub(crate) fn undistort_step(
    width: u32,
    height: u32,
    camera: &[f32; 4],
    coeffs: &[f32; 5],
) -> Step {
    let (c, d) = (camera.map(f32::to_bits), coeffs.map(f32::to_bits));
    let u: [u32; 16] = [
        width, height, 0, 0, c[0], c[1], c[2], c[3], d[0], d[1], d[2], d[3], d[4], 0, 0, 0,
    ];
    Step {
        kernel: KernelId::Undistort,
        uniforms: vec![bytemuck::cast_slice(&u).to_vec()],
        tables: Vec::new(),
        grid: (width, height),
    }
}

/// Lens distortion removal; pixels that would come from outside the picture are transparent black. RGBA only.
/// CPU twin: [`oxipix_imgproc::undistort::undistort`].
#[cfg(feature = "imgproc")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Undistort {
    /// Pinhole camera of the picture.
    pub intrinsics: oxipix_imgproc::undistort::Intrinsics,
    /// Lens distortion coefficients.
    pub distortion: oxipix_imgproc::undistort::Distortion,
}

#[cfg(feature = "imgproc")]
impl Kernel for Undistort {
    fn step(&self, width: u32, height: u32) -> Step {
        let (k, d) = (&self.intrinsics, &self.distortion);
        undistort_step(
            width,
            height,
            &[k.fx, k.fy, k.cx, k.cy],
            &[d.k1, d.k2, d.p1, d.p2, d.k3],
        )
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let copy = image::RgbaImage::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        oxipix_imgproc::undistort::undistort(&copy, &self.intrinsics, &self.distortion).into_raw()
    }
}

#[cfg(feature = "imgproc")]
impl GpuOp for Undistort {}

/// Bilinear resize of grey pictures with `INTER_LINEAR_EXACT`, the pyramid step of ORB. Gray only.
/// CPU twin: [`oxipix_imgproc::geometry::resize::resize`] with [`ResizeCompat::Exact`].
///
/// [`ResizeCompat::Exact`]: oxipix_imgproc::geometry::resize::ResizeCompat::Exact
#[cfg(feature = "imgproc")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResizeExact {
    /// Width of the result.
    pub width: u32,
    /// Height of the result.
    pub height: u32,
}

#[cfg(feature = "imgproc")]
impl Kernel for ResizeExact {
    fn step(&self, width: u32, height: u32) -> Step {
        use oxipix_imgproc::geometry::resize::exact_axis;
        let dims = [width, height, self.width, self.height];
        let mut taps = exact_axis(width as usize, self.width as usize);
        taps.extend(exact_axis(height as usize, self.height as usize));
        Step {
            kernel: KernelId::ResizeExact,
            uniforms: vec![bytemuck::cast_slice(&dims).to_vec()],
            tables: vec![bytemuck::cast_slice(&taps).to_vec()],
            grid: (GpuChannels::Gray.words_per_row(self.width), self.height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};
        let copy = image::GrayImage::from_raw(width, height, pixels.to_vec())
            .expect("buffer matches dimensions");
        resize(&copy, self.width, self.height, ResizeCompat::Exact).into_raw()
    }
}

#[cfg(feature = "imgproc")]
impl GpuOp for ResizeExact {
    fn output_size(&self, _: u32, _: u32) -> (u32, u32) {
        (self.width, self.height)
    }

    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Gray).then_some(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_kernel_row_is_padded_to_a_vec4() {
        let step = Convolve3x3 { kernel: [1.0; 9] }.step(5, 3);
        let weights: Vec<f32> = bytemuck::pod_collect_to_vec(&step.uniforms[0]);
        assert_eq!(weights[3..5], [0.0, 1.0]);
        assert_eq!(step.grid, (5, 3));
    }
}
