//! The resident threshold against its CPU twin, on every byte. Skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma};
use oxipix_gpu::{GaussianBlur, GpuChannels, GpuContext, GpuOp, Threshold};
use oxipix_imgproc::threshold::{otsu_level, threshold_binary};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    GpuContext::new()
        .map_err(|error| eprintln!("skipped: {error}"))
        .ok()
}

/// Pictures with a histogram that is wide, narrow, two-valued, two-valued with noise and flat.
fn pictures(width: u32, height: u32) -> [GrayImage; 5] {
    [
        GrayImage::from_fn(width, height, |x, y| {
            Luma([((x * y) ^ (x * 89 + y * 151)).to_le_bytes()[0]])
        }),
        GrayImage::from_fn(width, height, |x, y| Luma([((x * x + y) % 7) as u8 + 100])),
        GrayImage::from_fn(width, height, |x, y| {
            Luma([if (x / 3 + y / 5) % 2 == 0 { 20 } else { 230 }])
        }),
        GrayImage::from_fn(width, height, |x, y| {
            let noise = ((x * 31 + y * 17) % 9) as u8;
            Luma([if x * 2 < width {
                40 + noise
            } else {
                180 + noise
            }])
        }),
        GrayImage::from_pixel(width, height, Luma([9])),
    ]
}

#[rstest]
#[case(Threshold::otsu())]
#[case(Threshold::binary(0))]
#[case(Threshold::binary(100))]
#[case(Threshold::binary(255))]
fn thresholds_equal_the_cpu(
    context: Option<GpuContext>,
    #[case] op: Threshold,
    #[values((1, 1), (2, 3), (5, 1), (3, 40), (64, 16), (67, 45), (131, 3), (300, 200))] size: (
        u32,
        u32,
    ),
) {
    let Some(ctx) = context else { return };
    for picture in pictures(size.0, size.1) {
        let twin = op.run_cpu(picture.as_raw(), size.0, size.1, GpuChannels::Gray);
        let want = twin.unwrap();
        let out = ctx.chain().then(op).run(&ctx.upload(&picture).unwrap());
        assert_eq!(
            out.unwrap().download::<Luma<u8>>().unwrap().into_raw(),
            want
        );
    }
}

#[rstest]
fn the_twin_is_the_cpu_kernel() {
    let picture = &pictures(67, 45)[3];
    let want = threshold_binary(picture, otsu_level(picture)).into_raw();
    let twin = Threshold::otsu().run_cpu(picture.as_raw(), 67, 45, GpuChannels::Gray);
    assert_eq!(twin.unwrap(), want);
}

/// Blur, an Otsu threshold and a fixed one in one submission: the second reads the unspecified padding of the
/// first, and every run counts anew.
#[rstest]
fn thresholds_chain_without_a_readback(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let (blur, otsu, fixed) = (
        GaussianBlur::new(1.0),
        Threshold::otsu(),
        Threshold::binary(0),
    );
    let chain = ctx.chain().then(blur).then(otsu).then(fixed);
    for picture in pictures(65, 33) {
        let mut bytes = picture.as_raw().clone();
        bytes = blur.run_cpu(&bytes, 65, 33, GpuChannels::Gray).unwrap();
        bytes = otsu.run_cpu(&bytes, 65, 33, GpuChannels::Gray).unwrap();
        bytes = fixed.run_cpu(&bytes, 65, 33, GpuChannels::Gray).unwrap();
        let out = chain.run(&ctx.upload(&picture).unwrap()).unwrap();
        assert_eq!(out.download::<Luma<u8>>().unwrap().into_raw(), bytes);
    }
}

#[rstest]
fn colour_pictures_are_rejected(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = image::RgbaImage::new(4, 4);
    let input = ctx.upload(&picture).unwrap();
    assert!(ctx.chain().then(Threshold::otsu()).run(&input).is_err());
}
