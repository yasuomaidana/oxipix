//! The resident template matching against `oxipix_imgproc::template::match_template`: the same scores up to
//! rounding. Skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma};
use oxipix_gpu::{GpuChannels, GpuContext, GpuError, match_template};
use oxipix_imgproc::template::{self, Method};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

fn noise(width: u32, height: u32, seed: u32) -> GrayImage {
    let mut state = seed | 1;
    GrayImage::from_fn(width, height, |_, _| {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        Luma([(state >> 11) as u8])
    })
}

#[rstest]
#[case::small(37, 29, 7, 5)]
#[case::square(48, 30, 16, 16)]
#[case::whole(31, 17, 31, 17)]
#[case::one_pixel(20, 20, 1, 1)]
#[case::flat_row(64, 9, 8, 3)]
#[case::tutorial(451, 300, 40, 40)]
#[case::wide_template(200, 150, 70, 41)]
#[case::odd_width(203, 51, 13, 6)]
#[case::no_pad(64, 40, 16, 8)]
fn resident_scores_equal_the_cpu(
    context: Option<GpuContext>,
    #[case] width: u32,
    #[case] height: u32,
    #[case] tw: u32,
    #[case] th: u32,
    #[values(
        Method::Sse,
        Method::SseNormalized,
        Method::Ccorr,
        Method::CcorrNormalized
    )]
    method: Method,
) {
    let Some(ctx) = context else { return };
    let picture = noise(width, height, 7);
    let patch = noise(tw, th, 99);
    let want = template::match_template(&picture, &patch, method).unwrap();
    let resident = ctx.upload(&picture).unwrap();
    // Twice: the second run takes its buffers from the pool.
    for _ in 0..2 {
        let got = match_template(&ctx, &resident, &patch, method)
            .unwrap()
            .unwrap();
        assert_eq!(got.dimensions(), want.dimensions());
        let scale = want.iter().fold(1.0f32, |a, v| a.max(v.abs()));
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((g - w).abs() <= 2e-4 * scale, "{g} vs {w} (scale {scale})");
        }
    }
}

#[test]
fn the_best_match_is_where_the_template_was_cut() {
    let Some(ctx) = context() else { return };
    let picture = noise(90, 60, 3);
    let patch = image::imageops::crop_imm(&picture, 31, 13, 12, 9).to_image();
    let resident = ctx.upload(&picture).unwrap();
    let scores = match_template(&ctx, &resident, &patch, Method::Sse)
        .unwrap()
        .unwrap();
    let best = scores
        .enumerate_pixels()
        .min_by(|a, b| a.2.0[0].total_cmp(&b.2.0[0]))
        .unwrap();
    assert_eq!((best.0, best.1), (31, 13));
    assert!(best.2.0[0] < 1.0);
}

#[test]
fn bad_inputs_are_refused() {
    let Some(ctx) = context() else { return };
    let picture = noise(10, 10, 1);
    let resident = ctx.upload(&picture).unwrap();
    for patch in [
        GrayImage::new(0, 3),
        GrayImage::new(11, 3),
        GrayImage::new(3, 11),
    ] {
        assert!(
            match_template(&ctx, &resident, &patch, Method::Sse)
                .unwrap()
                .is_none()
        );
    }
    let colour = ctx.upload(&image::RgbaImage::new(10, 10)).unwrap();
    assert_eq!(colour.channels(), GpuChannels::Rgba);
    assert!(matches!(
        match_template(&ctx, &colour, &noise(3, 3, 2), Method::Sse),
        Err(GpuError::UnsupportedChannels(GpuChannels::Rgba))
    ));
    let other = pollster::block_on(GpuContext::new_async()).unwrap();
    let foreign = other.upload(&picture).unwrap();
    assert!(matches!(
        match_template(&ctx, &foreign, &noise(3, 3, 2), Method::Sse),
        Err(GpuError::ForeignImage)
    ));
}
