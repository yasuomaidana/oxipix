//! Rectangular erosion and dilation of resident grey pictures.

use image::GrayImage;
use oxipix_imgproc::morph::{dilate, erode};

use crate::GpuChannels;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};

/// The one pass of both operations; `flip` is all ones for dilation, which is the erosion of the inverted
/// picture, inverted.
fn pass(width: u32, height: u32, (rx, ry): (u32, u32), flip: u32) -> Step {
    // A radius beyond the far edge reaches no further pixel.
    let radii = [rx.min(width - 1), ry.min(height - 1)];
    let params = [width, height, radii[0], radii[1], flip, 0, 0, 0];
    Step {
        kernel: KernelId::Morph,
        uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
        tables: Vec::new(),
        grid: (GpuChannels::Gray.words_per_row(width), height),
    }
}

fn picture(pixels: &[u8], width: u32, height: u32) -> GrayImage {
    GrayImage::from_raw(width, height, pixels.to_vec()).expect("buffer matches dimensions")
}

/// Declares the public operation `$name`, whose CPU twin is `$twin`.
macro_rules! morph_op {
    ($(#[$doc:meta])* $name:ident, $twin:ident, $flip:expr) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct $name {
            /// Pixels of the window to the left and to the right of its centre.
            pub rx: u32,
            /// Rows of the window above and below its centre.
            pub ry: u32,
        }

        impl Kernel for $name {
            fn step(&self, width: u32, height: u32) -> Step {
                pass(width, height, (self.rx, self.ry), $flip)
            }

            fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
                $twin(&picture(pixels, width, height), self.rx, self.ry).into_raw()
            }
        }

        impl GpuOp for $name {
            fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
                (input == GpuChannels::Gray).then_some(input)
            }
        }
    };
}

morph_op!(
    /// Erosion: the minimum over the `(2 * rx + 1) x (2 * ry + 1)` window around every pixel; pixels outside
    /// the picture do not take part. Gray only, byte-equal to the CPU twin [`oxipix_imgproc::morph::erode`].
    ///
    /// The one pass costs time in proportion to the window's area. For a large window chain `Erode { rx, ry: 0 }`
    /// and `Erode { rx: 0, ry }`, which give the same result at a cost in proportion to `rx + ry`.
    Erode,
    erode,
    0
);

morph_op!(
    /// Dilation: the maximum over the `(2 * rx + 1) x (2 * ry + 1)` window around every pixel; pixels outside
    /// the picture do not take part. Gray only, byte-equal to the CPU twin [`oxipix_imgproc::morph::dilate`].
    ///
    /// The one pass costs time in proportion to the window's area. For a large window chain `Dilate { rx, ry: 0 }`
    /// and `Dilate { rx: 0, ry }`, which give the same result at a cost in proportion to `rx + ry`.
    Dilate,
    dilate,
    u32::MAX
);
