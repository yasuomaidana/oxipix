//! `ConvertScale` on the GPU equals `oxipix_imgproc::arith::convert_scale` byte for byte.
//! Every test that needs a device is skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{ConvertScale, GpuChannels, GpuContext, GpuOp};
use oxipix_imgproc::arith::convert_scale;
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

/// Widths that are not a multiple of four leave padding in the last word of a grey row.
#[rstest]
#[case::tutorial(1.3, 40.0)]
#[case::inverted(-1.0, 255.0)]
#[case::float_fallback(0.39, -10.0)]
#[case::steep(37.25, -2000.0)]
fn grey_pictures_equal_the_cpu(
    context: Option<GpuContext>,
    #[case] alpha: f32,
    #[case] beta: f32,
    #[values((1, 1), (67, 45), (256, 3), (601, 17))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let picture = GrayImage::from_fn(size.0, size.1, |x, y| Luma([(x + 7 * y) as u8]));
    let op = ConvertScale { alpha, beta };
    let out = ctx
        .chain()
        .then(op)
        .run(&ctx.upload(&picture).unwrap())
        .unwrap();
    assert_eq!(
        out.download::<Luma<u8>>().unwrap(),
        convert_scale(&picture, alpha, beta)
    );
}

#[rstest]
fn colour_pictures_and_chains_equal_the_cpu(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = RgbaImage::from_fn(67, 45, |x, y| {
        Rgba([(x * 3) as u8, (y * 5) as u8, ((x + y) % 31) as u8, 200])
    });
    let (first, second) = (
        ConvertScale {
            alpha: 1.3,
            beta: 40.0,
        },
        ConvertScale {
            alpha: -0.7,
            beta: 210.0,
        },
    );
    let out = ctx
        .chain()
        .then(first)
        .then(second)
        .run(&ctx.upload(&picture).unwrap())
        .unwrap();
    let once = convert_scale(&picture, first.alpha, first.beta);
    let twice = convert_scale(&once, second.alpha, second.beta);
    assert_eq!(out.download::<Rgba<u8>>().unwrap(), twice);
}

#[rstest]
#[case(GpuChannels::Gray)]
#[case(GpuChannels::Rgba)]
fn the_cpu_twin_keeps_the_layout_and_is_the_cpu_kernel(#[case] channels: GpuChannels) {
    let op = ConvertScale {
        alpha: 1.3,
        beta: 40.0,
    };
    let pixels: Vec<u8> = (0..6 * channels.count()).collect();
    let picture = GrayImage::from_raw(pixels.len() as u32, 1, pixels.clone()).unwrap();
    assert_eq!(op.output_channels(channels), Some(channels));
    assert_eq!(
        op.run_cpu(&pixels, 3, 2, channels).unwrap(),
        convert_scale(&picture, 1.3, 40.0).into_raw()
    );
}
