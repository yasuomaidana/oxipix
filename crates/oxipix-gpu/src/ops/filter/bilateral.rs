//! The bilateral filter as a chain operation.

use image::{GrayImage, RgbaImage};
use oxipix_imgproc::bilateral::{bilateral_filter, plan_buffers};

use crate::op::sealed::{Kernel, KernelId, Step};
use crate::{GpuChannels, GpuOp};

/// Edge-preserving smoothing of grey or RGBA pictures (alpha counts as a channel, as on the CPU). The sums are
/// `f32` as on the CPU, but shader compilers may fuse or reorder them, so a byte can differ by one.
/// CPU twin: [`oxipix_imgproc::bilateral::bilateral_filter`].
///
/// # Panics
///
/// Running it panics when a sigma is not positive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Bilateral {
    /// Window half-size; zero copies the picture.
    pub radius: u32,
    /// How different two pixels may be and still mix.
    pub sigma_color: f32,
    /// How far apart two pixels may be and still mix.
    pub sigma_space: f32,
}

impl Bilateral {
    fn check(&self) {
        assert!(
            self.sigma_color > 0.0 && self.sigma_space > 0.0,
            "the sigmas must be positive"
        );
    }
}

impl Kernel for Bilateral {
    fn step(&self, width: u32, height: u32) -> Step {
        self.step_for(width, height, GpuChannels::Rgba)
    }

    fn step_for(&self, width: u32, height: u32, channels: GpuChannels) -> Step {
        self.check();
        let (taps, colour) = plan_buffers(
            self.radius,
            channels.count(),
            self.sigma_color,
            self.sigma_space,
        );
        let dims = [
            width,
            height,
            u32::from(channels.count()),
            taps.len() as u32 / 3,
        ];
        Step {
            kernel: KernelId::Bilateral,
            uniforms: vec![bytemuck::cast_slice(&dims).to_vec()],
            tables: vec![
                bytemuck::cast_slice(&taps).to_vec(),
                bytemuck::cast_slice(&colour).to_vec(),
            ],
            grid: (channels.words_per_row(width), height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, channels: GpuChannels) -> Vec<u8> {
        self.check();
        let Self {
            radius,
            sigma_color,
            sigma_space,
        } = *self;
        let pixels = pixels.to_vec();
        match channels {
            GpuChannels::Gray => {
                let image = GrayImage::from_raw(width, height, pixels).expect("sized to fit");
                bilateral_filter(&image, radius, sigma_color, sigma_space).into_raw()
            }
            GpuChannels::Rgba => {
                let image = RgbaImage::from_raw(width, height, pixels).expect("sized to fit");
                bilateral_filter(&image, radius, sigma_color, sigma_space).into_raw()
            }
        }
    }
}

impl GpuOp for Bilateral {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        Some(input)
    }
}
