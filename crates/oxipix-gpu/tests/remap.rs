//! The remap of a chain equals the CPU `remap` byte for byte.
//! Every test that needs a device is skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

mod common;

use common::picture;
use image::Rgba;
use oxipix_gpu::{GpuChannels, GpuContext, GpuError, GpuOp, Remap};
use oxipix_imgproc::geometry::warp::remap;
use rstest::rstest;

/// One position per destination pixel: the pixel's own, turned by `radians`, scaled and shifted by `shift`.
fn turned(width: u32, height: u32, radians: f32, scale: f32, shift: (f32, f32)) -> Vec<(f32, f32)> {
    let (s, c) = radians.sin_cos();
    (0..width * height)
        .map(|i| {
            let (x, y) = ((i % width) as f32, (i / width) as f32);
            (
                (c * x - s * y) * scale + shift.0,
                (s * x + c * y) * scale + shift.1,
            )
        })
        .collect()
}

#[rstest]
#[case::identity(turned(131, 97, 0.0, 1.0, (0.0, 0.0)), (131, 97))]
#[case::halves_of_the_fraction(turned(131, 97, 0.0, 1.0, (1.0 / 512.0, 1.0 / 8192.0)), (131, 97))]
#[case::turned_larger(turned(200, 150, 0.5, 1.3, (-30.0, 10.0)), (200, 150))]
#[case::outside(turned(33, 17, 0.0, 1.0, (500.0, 0.0)), (33, 17))]
#[case::not_numbers(vec![(f32::NAN, 1.0), (1.0, f32::INFINITY), (-0.0, -0.0), (130.0, 96.0)], (2, 2))]
fn the_gpu_remap_equals_the_cpu_remap(
    #[case] map: Vec<(f32, f32)>,
    #[case] (width, height): (u32, u32),
) {
    let source = picture(131, 97);
    let want = remap(&source, &map, (width, height));
    let op = Remap { map, width, height };
    let twin = op
        .run_cpu(source.as_raw(), 131, 97, GpuChannels::Rgba)
        .unwrap();
    assert_eq!(twin, want.as_raw().as_slice());
    assert_eq!(op.output_size(131, 97), (width, height));
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let input = ctx.upload(&source).unwrap();
    let out = ctx.chain().then(op).run(&input).unwrap();
    assert_eq!(out.download::<Rgba<u8>>().unwrap(), want);
}

#[test]
fn a_map_over_the_binding_limit_is_an_error() {
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let input = ctx.upload(&picture(4, 4)).unwrap();
    // Eight bytes a pixel: this map is just over the 128 MiB a binding holds by default, its result well under.
    let (width, height) = (4096, 4097);
    let op = Remap {
        map: vec![(0.0, 0.0); (width * height) as usize],
        width,
        height,
    };
    let result = ctx.chain().then(op).run(&input);
    assert!(matches!(result, Err(GpuError::TooLarge(_))));
}
