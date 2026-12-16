//! The resident Laplacian against its CPU twin, on every byte. Skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{GaussianBlur, GpuChannels, GpuContext, GpuOp, Laplacian};
use oxipix_imgproc::gradient::{laplacian, normalize_abs, scale_abs};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

fn noisy(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        Luma([((x.wrapping_mul(2654435761) >> 7).wrapping_add(y * 40503) % 256) as u8])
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
        let twin = op.run_cpu(picture.as_raw(), size.0, size.1, GpuChannels::Gray);
        assert_eq!(twin.unwrap(), want);
        let out = ctx.chain().then(op).run(&ctx.upload(&picture).unwrap());
        assert_eq!(
            out.unwrap().download::<Luma<u8>>().unwrap().into_raw(),
            want
        );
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
        let out = chain.run(&ctx.upload(&picture).unwrap());
        assert_eq!(
            out.unwrap().download::<Luma<u8>>().unwrap().into_raw(),
            twice.unwrap()
        );
    }
}

#[rstest]
fn colour_pictures_are_rejected(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = RgbaImage::from_pixel(4, 4, Rgba([1, 2, 3, 4]));
    let input = ctx.upload(&picture).unwrap();
    assert!(
        ctx.chain()
            .then(Laplacian::normalized())
            .run(&input)
            .is_err()
    );
}
