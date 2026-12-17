//! `PyrDown` on the GPU equals `oxipix_imgproc::pyramid::pyr_down` byte for byte.
//! Every test that needs a device is skipped when there is no GPU adapter.

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{GpuChannels, GpuContext, GpuOp, PyrDown};
use oxipix_imgproc::pyramid::pyr_down;
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

#[rstest]
#[case::size_1x1((1, 1))]
#[case::size_1x9((1, 9))]
#[case::size_2x2((2, 2))]
#[case::size_9x1((9, 1))]
#[case::size_3x5((3, 5))]
#[case::size_67x45((67, 45))]
#[case::size_256x3((256, 3))]
#[case::size_601x17((601, 17))]
fn grey_pictures_equal_the_cpu(context: Option<GpuContext>, #[case] size: (u32, u32)) {
    let Some(ctx) = context else { return };
    let picture = GrayImage::from_fn(size.0, size.1, |x, y| {
        Luma([(x * x * 37 + y * 11 + 5) as u8])
    });
    let out = ctx
        .chain()
        .then(PyrDown)
        .run(&ctx.upload(&picture).unwrap())
        .unwrap();
    assert_eq!(out.download::<Luma<u8>>().unwrap(), pyr_down(&picture));
}

#[rstest]
fn colour_pictures_and_chains_equal_the_cpu(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = RgbaImage::from_fn(67, 45, |x, y| {
        Rgba([(x * 3) as u8, (y * 5 + x) as u8, ((x * y) % 251) as u8, 200])
    });
    let out = ctx
        .chain()
        .then(PyrDown)
        .then(PyrDown)
        .run(&ctx.upload(&picture).unwrap())
        .unwrap();
    assert_eq!(
        out.download::<Rgba<u8>>().unwrap(),
        pyr_down(&pyr_down(&picture))
    );
}

#[rstest]
fn the_cpu_twin_equals_the_cpu_kernel() {
    let picture = RgbaImage::from_fn(33, 21, |x, y| Rgba([x as u8, y as u8, (x ^ y) as u8, 255]));
    let twin = PyrDown
        .run_cpu(picture.as_raw(), 33, 21, GpuChannels::Rgba)
        .unwrap();
    assert_eq!(twin, pyr_down(&picture).into_raw());
}
