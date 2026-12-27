//! The resident Laplacian against its CPU twin, on every byte. Skipped when there is no GPU adapter.

use image::{GrayImage, Luma};
use oxipix_gpu::{GaussianBlur, GpuChannels, GpuContext, GpuOp, Laplacian};
use oxipix_imgproc::gradient::{laplacian, normalize_abs, scale_abs};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    GpuContext::new()
        .map_err(|error| eprintln!("skipped: {error}"))
        .ok()
}

/// Uneven content: the bits of a product mixed with a diagonal ramp.
fn noisy(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        Luma([((x * y) ^ (x * 89 + y * 151)).to_le_bytes()[0]])
    })
}

/// A gentle picture, whose strongest response is small, and black and white squares, whose is 1020.
fn pictures(width: u32, height: u32) -> [GrayImage; 4] {
    [
        noisy(width, height),
        GrayImage::from_fn(width, height, |x, y| Luma([((x * x + y) % 7) as u8])),
        GrayImage::from_fn(width, height, |x, y| Luma([((x + y) % 2 * 255) as u8])),
        GrayImage::from_pixel(width, height, Luma([9])),
    ]
}

#[rstest]
#[case(Laplacian::normalized(), normalize_abs)]
#[case(Laplacian::absolute(), scale_abs)]
fn laplacians_equal_the_cpu(
    context: Option<GpuContext>,
    #[case] op: Laplacian,
    #[case] view: fn(&oxipix_imgproc::gradient::Response) -> GrayImage,
    #[values((1, 1), (2, 3), (5, 1), (3, 40), (64, 16), (67, 45), (131, 3))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    for picture in pictures(size.0, size.1) {
        let want = view(&laplacian(&picture)).into_raw();
        crate::assert_derivative(&ctx, (ctx.chain().then(op), &op), &picture, &want);
    }
}

/// Blur, Laplacian and a second Laplacian in one submission: each reads the unspecified padding of the one
/// before, and every run starts the measurement anew.
#[rstest]
fn laplacians_chain_without_a_readback(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let (blur, op) = (GaussianBlur::new(1.0), Laplacian::normalized());
    let chain = ctx.chain().then(blur).then(op).then(op);
    for picture in pictures(65, 33) {
        let soft = blur.run_cpu(picture.as_raw(), 65, 33, GpuChannels::Gray);
        let once = op.run_cpu(&soft.unwrap(), 65, 33, GpuChannels::Gray);
        let twice = op.run_cpu(&once.unwrap(), 65, 33, GpuChannels::Gray);
        crate::assert_resident(&ctx, &chain, &picture, &twice.unwrap());
    }
}

#[rstest]
fn colour_pictures_are_rejected(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    crate::assert_rejects_colour(&ctx, &ctx.chain().then(Laplacian::normalized()));
}
