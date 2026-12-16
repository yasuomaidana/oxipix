//! The homography warp of a chain equals the CPU `warp_perspective` byte for byte.
//! Every test that needs a device is skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{Rgba, RgbaImage};
use oxipix_gpu::{GpuChannels, GpuContext, GpuOp, WarpHomography};
use oxipix_imgproc::geometry::warp::{homography, warp_perspective};
use rstest::rstest;

fn picture(width: u32, height: u32) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        let noise = x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503);
        Rgba((noise ^ (noise >> 13)).to_le_bytes())
    })
}

/// The map that straightens a skewed quadrilateral of a `width` x `height` picture, pulled in by `tilt`.
fn unwarp(width: u32, height: u32, tilt: f32) -> [f32; 9] {
    let (w, h) = (width as f32, height as f32);
    let page = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)];
    let quad = [
        (tilt * w, 0.02 * h),
        (0.97 * w, -tilt * h),
        (w, 0.98 * h),
        (-0.01 * w, (1.0 - tilt) * h),
    ];
    homography(&page, &quad).expect("four corners in general position")
}

#[rstest]
#[case::identity([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], (131, 97))]
#[case::halves_of_the_fraction([1.0, 0.0, 1.0 / 512.0, 0.0, 1.0, 1.0 / 8192.0, 0.0, 0.0, 1.0], (131, 97))]
#[case::power_of_two_denominator([4.0, 0.0, 2.0, 0.0, 4.0, 1.0, 0.0, 0.0, 4.0], (131, 97))]
#[case::unwarp(unwarp(131, 97, 0.05), (131, 97))]
#[case::steep(unwarp(131, 97, 0.3), (200, 150))]
#[case::horizon([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -0.02, 0.0, 1.0], (131, 97))]
#[case::negative_denominator([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0], (131, 97))]
#[case::outside([1.0, 0.0, 500.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], (33, 17))]
fn the_gpu_warp_equals_the_cpu_warp(#[case] inv_h: [f32; 9], #[case] (width, height): (u32, u32)) {
    let source = picture(131, 97);
    let op = WarpHomography {
        inv_h,
        width,
        height,
    };
    let want = warp_perspective(&source, &inv_h, (width, height));
    let twin = op
        .run_cpu(source.as_raw(), 131, 97, GpuChannels::Rgba)
        .unwrap();
    assert_eq!(twin, want.as_raw().as_slice());
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let input = ctx.upload(&source).unwrap();
    let out = ctx.chain().then(op).run(&input).unwrap();
    let got = out.download::<Rgba<u8>>().unwrap();
    assert_eq!(got.dimensions(), (width, height));
    let differing = got
        .pixels()
        .zip(want.pixels())
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(differing, 0, "of {} pixels", width * height);
}

/// Full-HD pictures at several tilts: many different denominators, so the shader's reciprocal is exercised.
#[rstest]
#[case(0.02)]
#[case(0.13)]
#[case(0.27)]
#[case(0.41)]
fn a_large_warp_equals_the_cpu_warp(#[case] tilt: f32) {
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let source = picture(1920, 1080);
    let first = WarpHomography {
        inv_h: unwarp(1920, 1080, tilt),
        width: 1920,
        height: 1080,
    };
    let second = WarpHomography {
        inv_h: unwarp(640, 480, tilt / 2.0),
        width: 640,
        height: 480,
    };
    let chain = ctx.chain().then(first).then(second);
    let out = chain.run(&ctx.upload(&source).unwrap()).unwrap();
    let step = warp_perspective(&source, &first.inv_h, (first.width, first.height));
    let want = warp_perspective(&step, &second.inv_h, (second.width, second.height));
    assert!(out.download::<Rgba<u8>>().unwrap() == want);
}
