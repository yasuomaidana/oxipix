//! The affine warp of a chain equals the CPU `warp_affine` byte for byte.
//! Every test that needs a device is skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{Rgba, RgbaImage};
use oxipix_gpu::{GpuChannels, GpuContext, GpuOp, WarpAffine};
use oxipix_imgproc::geometry::warp::warp_affine;
use rstest::rstest;

fn picture(width: u32, height: u32) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        let noise = x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503);
        Rgba((noise ^ (noise >> 13)).to_le_bytes())
    })
}

/// `degrees` and `scale` about the middle of a 131 x 97 picture, shifted by `(dx, dy)`.
fn turn(degrees: f32, scale: f32, dx: f32, dy: f32) -> [f32; 6] {
    let (s, c) = degrees.to_radians().sin_cos();
    let (a, b) = (c * scale, -s * scale);
    [
        a,
        b,
        65.0 - a * 65.0 - b * 48.0 + dx,
        -b,
        a,
        48.0 + b * 65.0 - a * 48.0 + dy,
    ]
}

#[rstest]
#[case::identity([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (131, 97))]
#[case::half_pixel([1.0, 0.0, 0.5, 0.0, 1.0, 0.5], (131, 97))]
#[case::halves_of_the_fraction([1.0, 0.0, 1.0 / 512.0, 0.0, 1.0, 1.0 / 8192.0], (131, 97))]
#[case::rotate_and_shrink(turn(30.0, 1.0 / 0.6, 0.0, 0.0), (131, 97))]
#[case::rotate_and_grow(turn(-77.3, 0.31, 4.7, -9.1), (200, 150))]
#[case::half_turn([-1.0, 0.0, 130.0, 0.0, -1.0, 96.0], (131, 97))]
#[case::outside([1.0, 0.0, 500.0, 0.0, 1.0, 0.0], (33, 17))]
fn the_gpu_warp_equals_the_cpu_warp(#[case] inv: [f32; 6], #[case] (width, height): (u32, u32)) {
    let source = picture(131, 97);
    let op = WarpAffine { inv, width, height };
    let want = warp_affine(&source, &inv, (width, height));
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

#[rstest]
fn a_one_pixel_wide_source_is_warped_like_on_the_cpu() {
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let source = picture(1, 9);
    let inv = [0.0, 0.0, 0.0, 0.0, 0.7, 0.3];
    let out = ctx
        .chain()
        .then(WarpAffine {
            inv,
            width: 5,
            height: 14,
        })
        .run(&ctx.upload(&source).unwrap())
        .unwrap();
    assert_eq!(
        out.download::<Rgba<u8>>().unwrap(),
        warp_affine(&source, &inv, (5, 14))
    );
}

/// Every pixel of a full-HD picture at several angles: the positions span the whole range of the fractions.
#[rstest]
#[case(0.1)]
#[case(30.0)]
#[case(91.7)]
#[case(-163.2)]
fn a_large_warp_equals_the_cpu_warp(#[case] degrees: f32) {
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let source = picture(1920, 1080);
    let (s, c) = degrees.to_radians().sin_cos();
    let inv = [c * 1.31, -s * 1.31, 411.3, s * 1.31, c * 1.31, -97.9];
    let first = WarpAffine {
        inv,
        width: 1920,
        height: 1080,
    };
    let second = WarpAffine {
        inv: turn(-degrees, 0.83, 7.3, 2.9),
        width: 640,
        height: 480,
    };
    let chain = ctx.chain().then(first).then(second);
    let out = chain.run(&ctx.upload(&source).unwrap()).unwrap();
    let step = warp_affine(&source, &first.inv, (first.width, first.height));
    let want = warp_affine(&step, &second.inv, (second.width, second.height));
    assert!(out.download::<Rgba<u8>>().unwrap() == want);
}
