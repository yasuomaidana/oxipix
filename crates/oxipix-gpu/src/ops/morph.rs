//! Rectangular morphology of resident grey pictures: erosion, dilation, the hats and the gradient.

use image::GrayImage;
use oxipix_imgproc::morph::{black_hat, dilate, erode, gradient, top_hat};

use crate::GpuChannels;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Pass, Step};

/// Dilation is the erosion of the inverted picture, inverted.
const DILATE: u32 = u32::MAX;

/// A pass over packed grey pictures: one word per invocation.
fn grey_step(kernel: KernelId, params: &[u32], width: u32, height: u32) -> Step {
    Step {
        kernel,
        uniforms: vec![bytemuck::cast_slice(params).to_vec()],
        tables: Vec::new(),
        grid: (GpuChannels::Gray.words_per_row(width), height),
    }
}

/// The one pass of erosion (`flip` 0) and of dilation (`flip` [`DILATE`]).
fn pass(width: u32, height: u32, (rx, ry): (u32, u32), flip: u32) -> Step {
    // A radius beyond the far edge reaches no further pixel.
    let radii = [rx.min(width - 1), ry.min(height - 1)];
    let params = [width, height, radii[0], radii[1], flip, 0, 0, 0];
    grey_step(KernelId::Morph, &params, width, height)
}

/// The passes of a composite after its first filter: the second filter, then a difference. Pictures are numbered
/// as in [`Pass`].
#[derive(Clone, Copy)]
struct Composite {
    /// `flip` of the second filter.
    flip: u32,
    /// The picture that the second filter reads.
    reads: usize,
    /// The difference is `minuend - subtrahend`.
    minuend: usize,
    subtrahend: usize,
}

impl Composite {
    const fn new(flip: u32, reads: usize, minuend: usize, subtrahend: usize) -> Option<Self> {
        Some(Self {
            flip,
            reads,
            minuend,
            subtrahend,
        })
    }

    fn passes(self, width: u32, height: u32, radii: (u32, u32)) -> Vec<Pass> {
        let second = Pass {
            step: pass(width, height, radii, self.flip),
            source: self.reads,
            other: None,
        };
        let params = [width, height, 0, 0];
        let difference = Pass {
            step: grey_step(KernelId::Subtract, &params, width, height),
            source: self.minuend,
            other: Some(self.subtrahend),
        };
        vec![second, difference]
    }
}

fn picture(pixels: &[u8], width: u32, height: u32) -> GrayImage {
    GrayImage::from_raw(width, height, pixels.to_vec()).expect("buffer matches dimensions")
}

/// Declares the public operation `$name`, whose CPU twin is `$twin`: a first filter `$flip`, then the passes of
/// its [`Composite`], if it is one.
macro_rules! morph_op {
    ($(#[$doc:meta])* $name:ident, $twin:ident, $flip:expr, $then:expr) => {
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

            fn then(&self, width: u32, height: u32) -> Vec<Pass> {
                let then: Option<Composite> = $then;
                then.map_or_else(Vec::new, |c| c.passes(width, height, (self.rx, self.ry)))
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
    0,
    None
);

morph_op!(
    /// Dilation: the maximum over the `(2 * rx + 1) x (2 * ry + 1)` window around every pixel; pixels outside
    /// the picture do not take part. Gray only, byte-equal to the CPU twin [`oxipix_imgproc::morph::dilate`].
    ///
    /// The one pass costs time in proportion to the window's area. For a large window chain `Dilate { rx, ry: 0 }`
    /// and `Dilate { rx: 0, ry }`, which give the same result at a cost in proportion to `rx + ry`.
    Dilate,
    dilate,
    DILATE,
    None
);

morph_op!(
    /// White top-hat: the picture minus its opening. Gray only, byte-equal to the CPU twin
    /// [`oxipix_imgproc::morph::top_hat`].
    ///
    /// Three passes in one submission: erosion, dilation and the difference with the input. As in [`Erode`], the
    /// two filters cost time in proportion to the window's area.
    TopHat,
    top_hat,
    0,
    Composite::new(DILATE, 1, 0, 2)
);

morph_op!(
    /// Black top-hat: the closing minus the picture. Gray only, byte-equal to the CPU twin
    /// [`oxipix_imgproc::morph::black_hat`].
    ///
    /// Three passes in one submission: dilation, erosion and the difference with the input.
    BlackHat,
    black_hat,
    DILATE,
    Composite::new(0, 1, 2, 0)
);

morph_op!(
    /// Morphological gradient: dilation minus erosion. Gray only, byte-equal to the CPU twin
    /// [`oxipix_imgproc::morph::gradient`].
    ///
    /// Three passes in one submission: erosion, dilation and their difference.
    Gradient,
    gradient,
    0,
    Composite::new(DILATE, 0, 2, 1)
);
