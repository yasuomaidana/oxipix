//! The neighbourhood operations of a chain (Gaussian blur, `filter2d`, Laplacian, rectangular morphology, pyrDown and
//! linear resize) equal their CPU twins byte for byte; the bilateral filter is within one of its twin.
#![cfg(feature = "imgproc")]

mod bilateral;
mod filter2d;
mod gaussian;
mod laplacian;
mod morph;
mod pyr_down;
mod resize;
mod sobel;

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{GpuChain, GpuChannels, GpuContext, GpuOp};

/// Asserts that the CPU twin of `op` and `chain`, which is `op` alone on the device, both turn `picture`
/// into `want`.
fn assert_derivative(
    ctx: &GpuContext,
    (chain, op): (GpuChain<'_>, &dyn GpuOp),
    picture: &GrayImage,
    want: &[u8],
) {
    let (width, height) = picture.dimensions();
    let twin = op.run_cpu(picture.as_raw(), width, height, GpuChannels::Gray);
    assert_eq!(twin.unwrap(), want);
    assert_resident(ctx, &chain, picture, want);
}

/// Asserts that `chain` turns `picture` into `want`, with one upload and one readback.
fn assert_resident(ctx: &GpuContext, chain: &GpuChain<'_>, picture: &GrayImage, want: &[u8]) {
    let out = chain.run(&ctx.upload(picture).unwrap());
    let pixels = out.unwrap().download::<Luma<u8>>().unwrap();
    assert_eq!(pixels.into_raw(), want);
}

/// Asserts that `chain`, an operation on grey pictures, refuses a colour one.
fn assert_rejects_colour(ctx: &GpuContext, chain: &GpuChain<'_>) {
    let picture = RgbaImage::from_pixel(4, 4, Rgba([1, 2, 3, 4]));
    assert!(chain.run(&ctx.upload(&picture).unwrap()).is_err());
}
