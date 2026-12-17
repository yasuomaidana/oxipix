//! The resident histogram equalisation against its CPU twin, on every byte. Skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{EqualizeHist, GaussianBlur, GpuChannels, GpuContext, GpuOp};
use oxipix_imgproc::equalize::equalize_hist;
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    GpuContext::new()
        .map_err(|error| eprintln!("skipped: {error}"))
        .ok()
}

fn on_device(ctx: &GpuContext, picture: &GrayImage) -> Vec<u8> {
    let out = ctx
        .chain()
        .then(EqualizeHist)
        .run(&ctx.upload(picture).unwrap());
    out.unwrap().download::<Luma<u8>>().unwrap().into_raw()
}

/// Uneven content, a dark picture, a picture with only a few levels, a ramp and a flat one.
fn pictures(width: u32, height: u32) -> [GrayImage; 5] {
    [
        GrayImage::from_fn(width, height, |x, y| {
            Luma([((x * y) ^ (x * 89 + y * 151)).to_le_bytes()[0]])
        }),
        GrayImage::from_fn(width, height, |x, y| Luma([((x * x + y) % 40 + 30) as u8])),
        GrayImage::from_fn(width, height, |x, y| {
            Luma([[3, 90, 200][((x + y * 7) % 3) as usize]])
        }),
        GrayImage::from_fn(width, height, |x, y| {
            Luma([((x + y) * 255 / (width + height).max(1)) as u8])
        }),
        GrayImage::from_pixel(width, height, Luma([9])),
    ]
}

#[rstest]
fn equalisation_equals_the_cpu(
    context: Option<GpuContext>,
    #[values((1, 1), (2, 3), (5, 1), (3, 40), (64, 16), (67, 45), (131, 3), (300, 200))] size: (
        u32,
        u32,
    ),
) {
    let Some(ctx) = context else { return };
    for picture in pictures(size.0, size.1) {
        let want = equalize_hist(&picture).into_raw();
        let twin = EqualizeHist.run_cpu(picture.as_raw(), size.0, size.1, GpuChannels::Gray);
        assert_eq!(twin.unwrap(), want);
        assert_eq!(on_device(&ctx, &picture), want, "{size:?}");
    }
}

/// Levels whose share of the pixels is exactly one half of a step, where the CPU's two `f64` roundings decide:
/// one pixel of 0, `s * g` of 1 and `(t - s) * g` of 2, for every `t = 2 d` with `d` dividing 255.
#[rstest]
fn the_exact_halves_round_as_the_cpu_does(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    for d in [1u32, 3, 5, 15, 17, 51, 85, 255] {
        let t = 2 * d;
        for s in (1..t).step_by(2) {
            for g in [1, 2, 7] {
                let pixels: Vec<u8> = std::iter::once(0)
                    .chain((0..s * g).map(|_| 1))
                    .chain((s * g..t * g).map(|_| 2))
                    .collect();
                let width = pixels.len() as u32;
                let picture = GrayImage::from_raw(width, 1, pixels).unwrap();
                assert_eq!(
                    on_device(&ctx, &picture),
                    equalize_hist(&picture).into_raw(),
                    "d {d}, s {s}, g {g}"
                );
            }
        }
    }
}

#[rstest]
fn a_large_picture_equals_the_cpu(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = GrayImage::from_fn(1920, 1080, |x, y| {
        Luma([(((x * 7 + y * 3) ^ (x / 5)) % 251) as u8])
    });
    assert_eq!(
        on_device(&ctx, &picture),
        equalize_hist(&picture).into_raw()
    );
}

/// Equalise, blur and equalise again in one submission: every run counts anew, and the second equalisation
/// reads the picture the blur left, padding included.
#[rstest]
fn equalisation_chains_without_a_readback(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let blur = GaussianBlur::new(1.0);
    let chain = ctx.chain().then(EqualizeHist).then(blur).then(EqualizeHist);
    for picture in pictures(65, 33) {
        let mut want = picture.as_raw().clone();
        for step in [&EqualizeHist as &dyn GpuOp, &blur, &EqualizeHist] {
            want = step.run_cpu(&want, 65, 33, GpuChannels::Gray).unwrap();
        }
        let out = chain.run(&ctx.upload(&picture).unwrap()).unwrap();
        assert_eq!(out.download::<Luma<u8>>().unwrap().into_raw(), want);
    }
}

#[rstest]
fn colour_pictures_are_rejected(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = RgbaImage::from_pixel(4, 4, Rgba([1, 2, 3, 4]));
    let input = ctx.upload(&picture).unwrap();
    assert!(ctx.chain().then(EqualizeHist).run(&input).is_err());
}
