//! Operations of a [`GpuChain`](super::GpuChain) that live in modules of their own.

#[cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]
pub(crate) mod add_weighted;
#[cfg(feature = "imgproc")]
pub(crate) mod convert_scale;
#[cfg(feature = "imgproc")]
mod detect;
#[cfg(feature = "imgproc")]
pub(crate) mod distance;
#[cfg(feature = "imgproc")]
pub(crate) mod equalize;
#[cfg(feature = "imgproc")]
mod filter;
#[cfg(feature = "imgproc")]
mod in_range_hsv;
#[cfg(feature = "imgproc")]
pub(crate) mod median;
#[cfg(feature = "imgproc")]
pub(crate) mod threshold;
#[cfg(feature = "imgproc")]
use crate::op::sealed::{KernelId, Step};
#[cfg(feature = "imgproc")]
pub(crate) use detect::{canny, circles, hough, ssim, template};
#[cfg(feature = "imgproc")]
pub(crate) use filter::{
    bilateral, clahe, filter2d, gaussian, laplacian, morph, pyr_down, resize, sobel,
};

#[cfg(feature = "imgproc")]
/// The pass of a warp: the sizes, then the matrix, padded to whole 16-byte words.
fn warp_step(kernel: KernelId, matrix: &[f32], sizes: [u32; 4]) -> Step {
    let mut uniforms: Vec<u32> = sizes.to_vec();
    uniforms.extend(matrix.iter().map(|value| value.to_bits()));
    uniforms.resize(uniforms.len().next_multiple_of(4), 0);
    Step {
        kernel,
        uniforms: vec![bytemuck::cast_slice(&uniforms).to_vec()],
        tables: Vec::new(),
        grid: (sizes[2], sizes[3]),
    }
}

#[cfg(feature = "imgproc")]
/// Runs a CPU twin that takes an RGBA picture on the `pixels` of a chain.
fn on_rgba(
    pixels: &[u8],
    width: u32,
    height: u32,
    twin: impl FnOnce(&image::RgbaImage) -> image::RgbaImage,
) -> Vec<u8> {
    let picture = image::RgbaImage::from_raw(width, height, pixels.to_vec())
        .expect("buffer matches dimensions");
    twin(&picture).into_raw()
}

#[cfg(feature = "imgproc")]
/// Makes `$op`, a struct with `width`, `height` and the matrix `$matrix`, a chain operation whose CPU twin is
/// `oxipix_imgproc::geometry::warp::$twin`.
macro_rules! warp_operation {
    ($op:ident, $matrix:ident, $twin:ident) => {
        impl crate::op::sealed::Kernel for $op {
            fn step(&self, width: u32, height: u32) -> crate::op::sealed::Step {
                super::warp_step(
                    crate::op::sealed::KernelId::$op,
                    &self.$matrix,
                    [width, height, self.width, self.height],
                )
            }

            fn cpu(
                &self,
                pixels: &[u8],
                width: u32,
                height: u32,
                _: crate::GpuChannels,
            ) -> Vec<u8> {
                super::on_rgba(pixels, width, height, |picture| {
                    let size = (self.width, self.height);
                    oxipix_imgproc::geometry::warp::$twin(picture, &self.$matrix, size)
                })
            }
        }

        impl crate::GpuOp for $op {
            fn output_size(&self, _: u32, _: u32) -> (u32, u32) {
                (self.width, self.height)
            }
        }
    };
}

#[cfg(feature = "imgproc")]
mod remap;
#[cfg(feature = "imgproc")]
mod warp_affine;
#[cfg(feature = "imgproc")]
mod warp_perspective;

#[cfg(feature = "imgproc")]
pub use in_range_hsv::InRangeHsv;
#[cfg(feature = "imgproc")]
pub use remap::Remap;
#[cfg(feature = "imgproc")]
pub use warp_affine::WarpAffine;
#[cfg(feature = "imgproc")]
pub use warp_perspective::WarpHomography;
