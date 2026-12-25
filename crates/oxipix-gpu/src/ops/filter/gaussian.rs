//! Gaussian blur of resident grey and RGBA pictures.

use crate::GpuChannels;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};
use oxipix_imgproc::blur::{gaussian_blur_radius, gaussian_weights};

/// WGSL source of the kernel.
pub(crate) const WGSL: &str = include_str!("../../shaders/filter/gaussian_blur.wgsl");

/// Largest radius whose rows fit in the shared memory of a workgroup.
const MAX_RADIUS: u32 = 32;

/// Gaussian blur with `2 * radius + 1` taps in each direction and repeated edge pixels, equal to the CPU
/// [`gaussian_blur_radius`] on every byte. Gray and RGBA; alpha is blurred like the colour channels.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GaussianBlur, GpuContext};
///
/// # fn main() -> Result<(), oxipix_gpu::GpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let page = image::GrayImage::new(64, 48);
/// let out = ctx.chain().then(GaussianBlur::new(1.1)).run(&ctx.upload(&page)?)?;
/// assert_eq!((out.width(), out.height()), (64, 48));
/// # Ok(())
/// # }
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GaussianBlur {
    sigma: f32,
    radius: u32,
}

impl GaussianBlur {
    /// The blur of `oxipix_imgproc::blur::gaussian_blur`: `ceil(2 * sigma)` taps on each side.
    ///
    /// # Panics
    ///
    /// Panics when `sigma` is not positive or larger than 16.
    #[must_use]
    pub fn new(sigma: f32) -> Self {
        Self::with_radius(sigma, (2.0 * sigma).ceil().max(1.0) as u32)
    }

    /// The blur of [`gaussian_blur_radius`].
    ///
    /// # Panics
    ///
    /// Panics when `sigma` is not positive or `radius` is larger than 32.
    #[must_use]
    pub fn with_radius(sigma: f32, radius: u32) -> Self {
        assert!(sigma > 0.0, "sigma must be positive");
        assert!(
            radius <= MAX_RADIUS,
            "the radius must be at most {MAX_RADIUS}"
        );
        Self { sigma, radius }
    }

    /// The uniform block of the shader: size, radius, layout and weights.
    fn params(&self, width: u32, height: u32, channels: GpuChannels) -> [u32; 76] {
        let mut params = [0u32; 76];
        let grey = u32::from(channels == GpuChannels::Gray);
        let head = [
            width,
            height,
            channels.words_per_row(width),
            self.radius,
            grey,
        ];
        params[..head.len()].copy_from_slice(&head);
        for (slot, weight) in params[8..]
            .iter_mut()
            .zip(gaussian_weights(self.sigma, self.radius))
        {
            *slot = u32::from(weight);
        }
        params
    }
}

impl Kernel for GaussianBlur {
    fn step(&self, width: u32, height: u32) -> Step {
        self.step_for(width, height, GpuChannels::Rgba)
    }

    fn step_for(&self, width: u32, height: u32, channels: GpuChannels) -> Step {
        Step {
            kernel: KernelId::GaussianBlur,
            uniforms: vec![bytemuck::cast_slice(&self.params(width, height, channels)).to_vec()],
            tables: Vec::new(),
            grid: (channels.words_per_row(width), height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, channels: GpuChannels) -> Vec<u8> {
        let (sigma, radius) = (self.sigma, self.radius);
        match channels {
            GpuChannels::Gray => {
                let copy = image::GrayImage::from_raw(width, height, pixels.to_vec())
                    .expect("buffer matches dimensions");
                gaussian_blur_radius(&copy, sigma, radius).into_raw()
            }
            GpuChannels::Rgba => {
                let copy = image::RgbaImage::from_raw(width, height, pixels.to_vec())
                    .expect("buffer matches dimensions");
                gaussian_blur_radius(&copy, sigma, radius).into_raw()
            }
        }
    }
}

impl GpuOp for GaussianBlur {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        Some(input)
    }
}
