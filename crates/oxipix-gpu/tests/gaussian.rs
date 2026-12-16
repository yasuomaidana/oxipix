//! The resident Gaussian blur against its CPU twin, on every byte. Skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{GaussianBlur, GpuChannels, GpuContext, GpuOp};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

fn grey(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        Luma([((x.wrapping_mul(2654435761) >> 7).wrapping_add(y * 40503) % 256) as u8])
    })
}

fn rgba(width: u32, height: u32) -> RgbaImage {
    let base = grey(width, height);
    RgbaImage::from_fn(width, height, |x, y| {
        let v = base.get_pixel(x, y).0[0];
        Rgba([v, 255 - v, v / 3, v.wrapping_add(x as u8)])
    })
}

#[rstest]
fn grey_blurs_equal_the_twin(
    context: Option<GpuContext>,
    #[values(1, 2, 3, 7, 32)] radius: u32,
    #[values((1, 1), (3, 40), (64, 16), (67, 45), (131, 3))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let (op, picture) = (GaussianBlur::with_radius(2.0, radius), grey(size.0, size.1));
    let out = ctx.chain().then(op).run(&ctx.upload(&picture).unwrap());
    let want = op.run_cpu(picture.as_raw(), size.0, size.1, GpuChannels::Gray);
    assert_eq!(
        out.unwrap().download::<Luma<u8>>().unwrap().into_raw(),
        want.unwrap()
    );
}

#[rstest]
fn colour_blurs_equal_the_twin(
    context: Option<GpuContext>,
    #[values(0.4, 1.1, 3.0)] sigma: f32,
    #[values((1, 9), (16, 16), (67, 45))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let (op, picture) = (GaussianBlur::new(sigma), rgba(size.0, size.1));
    let out = ctx.chain().then(op).run(&ctx.upload(&picture).unwrap());
    let want = op.run_cpu(picture.as_raw(), size.0, size.1, GpuChannels::Rgba);
    assert_eq!(
        out.unwrap().download::<Rgba<u8>>().unwrap().into_raw(),
        want.unwrap()
    );
}

/// Two blurs in one submission, the second reading the unspecified padding of the first.
#[rstest]
fn blurs_chain_without_a_readback(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let (first, second) = (GaussianBlur::new(1.1), GaussianBlur::new(1.4));
    let picture = grey(65, 33);
    let out = ctx
        .chain()
        .then(first)
        .then(second)
        .run(&ctx.upload(&picture).unwrap());
    let once = first.run_cpu(picture.as_raw(), 65, 33, GpuChannels::Gray);
    let twice = second.run_cpu(&once.unwrap(), 65, 33, GpuChannels::Gray);
    assert_eq!(
        out.unwrap().download::<Luma<u8>>().unwrap().into_raw(),
        twice.unwrap()
    );
}

#[rstest]
#[case(0.0, 1)]
#[case(1.0, 33)]
#[should_panic]
fn invalid_parameters_panic(#[case] sigma: f32, #[case] radius: u32) {
    let _ = GaussianBlur::with_radius(sigma, radius);
}
