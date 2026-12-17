//! Rectangular erosion and dilation on resident grey pictures: byte-equal to the CPU twin, alone and chained.
//! Every test that needs a device is skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma};
use oxipix_gpu::{Dilate, Erode, GpuChannels, GpuContext, GpuError, GpuOp};
use oxipix_imgproc::morph;
use rstest::rstest;

fn noise(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        let mixed = x
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(y.wrapping_mul(0x85EB_CA6B));
        Luma([(mixed.wrapping_mul(0xC2B2_AE35) >> 24) as u8])
    })
}

/// The pictures a chain of `ops` gives on the device, and the one `expected` gives on the CPU.
fn assert_equal(picture: &GrayImage, ops: &[(bool, u32, u32)]) {
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let mut chain = ctx.chain();
    let mut expected = picture.clone();
    for &(erode, rx, ry) in ops {
        if erode {
            chain = chain.then(Erode { rx, ry });
            expected = morph::erode(&expected, rx, ry);
        } else {
            chain = chain.then(Dilate { rx, ry });
            expected = morph::dilate(&expected, rx, ry);
        }
    }
    let got = chain.run(&ctx.upload(picture).unwrap()).unwrap();
    assert_eq!(got.download::<Luma<u8>>().unwrap(), expected);
}

#[rstest]
fn one_operation_equals_the_cpu(
    #[values((1, 1), (5, 3), (16, 16), (67, 45), (130, 33))] size: (u32, u32),
    #[values((0, 0), (1, 1), (2, 2), (3, 1), (0, 4), (9, 0), (200, 200))] radii: (u32, u32),
    #[values(true, false)] erode: bool,
) {
    assert_equal(&noise(size.0, size.1), &[(erode, radii.0, radii.1)]);
}

#[rstest]
fn chains_equal_the_cpu(
    #[values(
        &[(true, 2, 2), (false, 2, 2)],
        &[(false, 3, 3), (true, 3, 3)],
        &[(true, 4, 0), (true, 0, 4)]
    )]
    ops: &[(bool, u32, u32)],
) {
    assert_equal(&noise(71, 39), ops);
}

#[rstest]
#[case(Erode { rx: 2, ry: 1 })]
#[case(Dilate { rx: 2, ry: 1 })]
fn the_twins_take_grey_only(#[case] op: impl GpuOp) {
    assert_eq!(
        op.output_channels(GpuChannels::Gray),
        Some(GpuChannels::Gray)
    );
    assert_eq!(op.output_size(9, 4), (9, 4));
    let refused = op.run_cpu(&[0; 16], 2, 2, GpuChannels::Rgba);
    assert!(matches!(refused, Err(GpuError::UnsupportedChannels(_))));
}
