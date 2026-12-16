//! `InRangeHsv`: equal to its CPU twin on every byte. Skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{Luma, Rgba, RgbaImage};
use oxipix_gpu::{GpuChannels, GpuContext, GpuError, GpuOp, InRangeHsv};
use oxipix_imgproc::threshold::HsvRange;
use rstest::rstest;

fn range(hue_low: u8, hue_high: u8, saturation: u8, value: u8) -> HsvRange {
    HsvRange {
        hue_low,
        hue_high,
        saturation,
        value,
    }
}

/// Every one of the 2^24 colours, once each.
fn every_colour() -> RgbaImage {
    RgbaImage::from_fn(4096, 4096, |x, y| {
        let [_, r, g, b] = (y * 4096 + x).to_be_bytes();
        Rgba([r, g, b, (x % 251) as u8])
    })
}

/// Widths that are not multiples of four leave padding in the last word of each grey row.
fn odd(width: u32) -> RgbaImage {
    RgbaImage::from_fn(width, 19, |x, y| {
        Rgba([
            (x * 37 + y) as u8,
            (y * 29) as u8,
            (x * 11 + y * 3) as u8,
            9,
        ])
    })
}

#[rstest]
#[case::every_colour_red(every_colour(), vec![range(244, 255, 128, 102), range(0, 11, 128, 102)])]
#[case::every_colour_wrapping(every_colour(), vec![range(200, 90, 1, 0)])]
#[case::width_1(odd(1), vec![range(0, 255, 0, 0)])]
#[case::width_6(odd(6), vec![range(20, 200, 40, 40)])]
#[case::width_67(odd(67), vec![range(100, 101, 0, 200), range(30, 29, 200, 0)])]
#[case::no_range(odd(9), Vec::new())]
fn the_gpu_equals_the_cpu(#[case] picture: RgbaImage, #[case] ranges: Vec<HsvRange>) {
    let Some(ctx) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let op = InRangeHsv { ranges };
    let (w, h) = picture.dimensions();
    let want = op
        .run_cpu(picture.as_raw(), w, h, GpuChannels::Rgba)
        .unwrap();
    let input = ctx.upload(&picture).unwrap();
    let out = ctx.chain().then(op).run(&input).unwrap();
    assert_eq!(out.channels(), GpuChannels::Gray);
    let got = out.download::<Luma<u8>>().unwrap().into_raw();
    let differing = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    assert_eq!((got.len(), differing), (want.len(), 0));
}

#[rstest]
fn only_rgba_pictures_are_accepted() {
    let op = InRangeHsv { ranges: Vec::new() };
    assert!(matches!(
        op.run_cpu(&[0; 4], 4, 1, GpuChannels::Gray),
        Err(GpuError::UnsupportedChannels(GpuChannels::Gray))
    ));
}
