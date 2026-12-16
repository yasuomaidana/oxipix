//! `oxipix_gpu::ssim` against its CPU twin, `oxipix_imgproc::quality::ssim`.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma, RgbaImage};
use oxipix_gpu::{GpuContext, GpuError, ssim};
use oxipix_imgproc::quality;
use rstest::rstest;

/// Reproducible noise.
fn noise(width: u32, height: u32, seed: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        let mixed = (x.wrapping_mul(374_761_393))
            .wrapping_add(y.wrapping_mul(668_265_263))
            .wrapping_add(seed.wrapping_mul(2_246_822_519));
        Luma([(mixed.wrapping_mul(mixed >> 13 | 1) >> 24) as u8])
    })
}

/// A smooth ramp with a little noise, and a brighter copy of it: the flat, bright windows are where `f32`
/// variances lose the most.
fn flat(width: u32, height: u32, offset: u8) -> GrayImage {
    let grain = noise(width, height, 9);
    GrayImage::from_fn(width, height, |x, y| {
        Luma([(200 + (x + y) % 40) as u8 + grain.get_pixel(x, y).0[0] % 4 + offset])
    })
}

/// Sizes around the word of four pixels, the workgroup of 16 and the block of 64 rows.
#[rstest]
#[case(11, 11)]
#[case(13, 74)]
#[case(26, 75)]
#[case(31, 139)]
#[case(451, 300)]
fn the_device_agrees_with_the_cpu(#[case] width: u32, #[case] height: u32) {
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let pairs = [
        (noise(width, height, 1), noise(width, height, 2)),
        (flat(width, height, 0), flat(width, height, 6)),
        (noise(width, height, 3), noise(width, height, 3)),
    ];
    for (a, b) in &pairs {
        let resident = [ctx.upload(a).unwrap(), ctx.upload(b).unwrap()];
        let device = ssim(ctx, &resident[0], &resident[1]).unwrap().unwrap();
        let cpu = quality::ssim(a, b).unwrap();
        assert!((device - cpu).abs() < 1e-4, "{device} against {cpu}");
        let own = ssim(ctx, &resident[0], &resident[0]).unwrap().unwrap();
        assert!((own - 1.0).abs() < 1e-6, "{own} against itself");
    }
}

#[test]
fn the_edge_cases_are_those_of_the_cpu() {
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let upload = |w, h| ctx.upload(&GrayImage::new(w, h)).unwrap();
    // Black pictures are the furthest from the centre of the shader's arithmetic.
    let black = upload(64, 48);
    let own = ssim(ctx, &black, &black).unwrap().unwrap();
    assert!((own - 1.0).abs() < 1e-6, "{own} against itself");
    assert_eq!(
        ssim(ctx, &upload(10, 40), &upload(10, 40)).unwrap(),
        Some(1.0)
    );
    assert_eq!(ssim(ctx, &upload(40, 40), &upload(40, 41)).unwrap(), None);
    let colour = ctx.upload(&RgbaImage::new(40, 40)).unwrap();
    assert!(matches!(
        ssim(ctx, &upload(40, 40), &colour),
        Err(GpuError::UnsupportedChannels(_))
    ));
    let other = GpuContext::new().unwrap();
    let foreign = other.upload(&GrayImage::new(40, 40)).unwrap();
    assert!(matches!(
        ssim(ctx, &foreign, &upload(40, 40)),
        Err(GpuError::ForeignImage)
    ));
}
