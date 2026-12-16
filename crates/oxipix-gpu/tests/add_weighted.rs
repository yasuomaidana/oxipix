//! `AddWeighted` on the GPU equals `oxipix_imgproc::arith::add_weighted` byte for byte.
//! Every test that needs a device is skipped when there is no GPU adapter.
#![cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]

use std::sync::Arc;

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{AddWeighted, ConvertScale, GpuChannels, GpuContext, GpuError, GpuOp};
use oxipix_imgproc::arith::{add_weighted, convert_scale};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

fn grey(width: u32, height: u32, step: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| Luma([(x * step + 7 * y) as u8]))
}

/// Widths that are not a multiple of four leave padding in the last word of a grey row.
#[rstest]
#[case::tutorial((0.5, 0.5, 0.0))]
#[case::unsharp((1.5, -0.5, 0.0))]
#[case::not_dyadic((0.3, 0.7, -3.3))]
#[case::not_a_number((f32::NAN, 1.0, 0.0))]
fn grey_pictures_equal_the_cpu(
    context: Option<GpuContext>,
    #[case] weights: (f32, f32, f32),
    #[values((1, 1), (67, 45), (256, 3), (601, 17))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let (first, second) = (grey(size.0, size.1, 1), grey(size.0, size.1, 13));
    let op = AddWeighted {
        other: Arc::new(ctx.upload(&second).unwrap()),
        alpha: weights.0,
        beta: weights.1,
        gamma: weights.2,
    };
    let want = add_weighted(&first, &second, weights).unwrap();
    assert_eq!(
        op.run_cpu(&first, size.0, size.1, GpuChannels::Gray)
            .unwrap(),
        *want
    );
    let out = ctx
        .chain()
        .then(op)
        .run(&ctx.upload(&first).unwrap())
        .unwrap();
    assert_eq!(out.download::<Luma<u8>>().unwrap(), want);
}

/// The second picture may be the result of an earlier chain, and the input of this one.
#[rstest]
fn colour_chains_blend_resident_results(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = RgbaImage::from_fn(67, 45, |x, y| {
        Rgba([(x * 3) as u8, (y * 5) as u8, ((x + y) % 31) as u8, 200])
    });
    let brighter = ConvertScale {
        alpha: 1.3,
        beta: 40.0,
    };
    let input = Arc::new(ctx.upload(&picture).unwrap());
    let blend = |other| AddWeighted {
        other,
        alpha: 1.5,
        beta: -0.5,
        gamma: 2.0,
    };
    let scaled = Arc::new(ctx.chain().then(brighter).run(&input).unwrap());
    let out = ctx
        .chain()
        .then(blend(Arc::clone(&scaled)))
        .then(blend(Arc::clone(&input)))
        .run(&input)
        .unwrap();
    let once = add_weighted(
        &picture,
        &convert_scale(&picture, 1.3, 40.0),
        (1.5, -0.5, 2.0),
    );
    let twice = add_weighted(&once.unwrap(), &picture, (1.5, -0.5, 2.0));
    assert_eq!(out.download::<Rgba<u8>>().unwrap(), twice.unwrap());
}

#[rstest]
#[case::wider(5, 3, GpuChannels::Gray)]
#[case::taller(4, 4, GpuChannels::Gray)]
#[case::other_layout(4, 3, GpuChannels::Rgba)]
fn a_second_picture_of_another_shape_is_refused(
    context: Option<GpuContext>,
    #[case] width: u32,
    #[case] height: u32,
    #[case] channels: GpuChannels,
) {
    let Some(ctx) = context else { return };
    let op = AddWeighted {
        other: Arc::new(ctx.create_image(width, height, channels).unwrap()),
        alpha: 0.5,
        beta: 0.5,
        gamma: 0.0,
    };
    let first = grey(4, 3, 1);
    let cpu = op.run_cpu(&first, 4, 3, GpuChannels::Gray);
    let chain = ctx.chain().then(op).run(&ctx.upload(&first).unwrap());
    for error in [cpu.err(), chain.err()] {
        match error {
            Some(GpuError::InvalidInput {
                width: w,
                height: h,
                ..
            }) => assert_eq!((w, h), (width, height)),
            Some(GpuError::UnsupportedChannels(found)) => assert_eq!(found, channels),
            other => panic!("unexpected {other:?}"),
        }
    }
}

#[rstest]
fn a_second_picture_of_another_context_is_refused(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let other = GpuContext::new().unwrap();
    let op = AddWeighted {
        other: Arc::new(other.upload(&grey(4, 3, 1)).unwrap()),
        alpha: 0.5,
        beta: 0.5,
        gamma: 0.0,
    };
    let result = ctx
        .chain()
        .then(op)
        .run(&ctx.upload(&grey(4, 3, 1)).unwrap());
    assert!(matches!(result, Err(GpuError::ForeignImage)));
}
