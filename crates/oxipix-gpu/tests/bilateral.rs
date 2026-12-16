//! Parity of the bilateral operation with its CPU twin, alone and inside a chain.
//! Every test that needs a device is skipped when there is no GPU adapter.

#![cfg(feature = "imgproc")]

use image::{GrayImage, ImageBuffer, Luma, Rgba, RgbaImage};
use oxipix_gpu::{Bilateral, GpuChannels, GpuContext, GpuOp, GpuPixel};
use rstest::rstest;

/// Noise over a ramp: flat enough for large weights, rough enough to reach the small ones.
fn sample(x: u32, y: u32, channel: u32) -> u8 {
    let noise = [(x, 1_664_525), (y, 1_013_904_223), (channel, 69_069)]
        .iter()
        .fold(0u32, |sum, (v, step)| {
            sum.wrapping_add(v.wrapping_mul(*step))
        })
        .wrapping_mul(2_654_435_761);
    (x + 2 * y + 40 * channel) as u8 / 2 + (noise >> 26) as u8
}

fn grey(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| Luma([sample(x, y, 0)]))
}

fn rgba(width: u32, height: u32) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        Rgba([0, 1, 2, 3].map(|c| sample(x, y, c)))
    })
}

/// Runs `ops` chained on `image` and as CPU twins; bytes may differ by one, from fused shader arithmetic.
fn assert_parity<P: GpuPixel>(image: &ImageBuffer<P, Vec<u8>>, ops: &[Bilateral]) {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let (w, h) = image.dimensions();
    let channels = P::CHANNELS;
    let mut chain = ctx.chain();
    let mut expected = image.as_raw().clone();
    for op in ops {
        chain = chain.then(*op);
        expected = op.run_cpu(&expected, w, h, channels).unwrap();
    }
    let out = chain.run(&ctx.upload(image).unwrap()).unwrap();
    assert_eq!(
        (out.width(), out.height(), out.channels()),
        (w, h, channels)
    );
    let got = out.download::<P>().unwrap().into_raw();
    let off = got
        .iter()
        .zip(&expected)
        .filter(|(a, b)| a.abs_diff(**b) > 1)
        .count();
    assert_eq!((got.len(), off), (expected.len(), 0));
}

#[rstest]
fn matches_its_twin(
    #[values((1, 1), (5, 3), (64, 48), (67, 45))] size: (u32, u32),
    #[values(0, 2, 5)] radius: u32,
) {
    let op = Bilateral {
        radius,
        sigma_color: 30.0,
        sigma_space: 2.0,
    };
    assert_parity(&grey(size.0, size.1), &[op]);
    assert_parity(&rgba(size.0, size.1), &[op]);
}

#[rstest]
fn matches_its_twin_inside_a_chain() {
    let op = Bilateral {
        radius: 2,
        sigma_color: 45.0,
        sigma_space: 3.0,
    };
    assert_parity(&grey(131, 77), &[op, op, op]);
    assert_parity(&rgba(131, 77), &[op, op, op]);
}

#[rstest]
#[case(GpuChannels::Gray)]
#[case(GpuChannels::Rgba)]
fn keeps_the_layout(#[case] channels: GpuChannels) {
    let op = Bilateral {
        radius: 1,
        sigma_color: 1.0,
        sigma_space: 1.0,
    };
    assert_eq!(op.output_channels(channels), Some(channels));
    assert_eq!(op.output_size(7, 9), (7, 9));
}

#[rstest]
#[should_panic(expected = "positive")]
fn a_non_positive_sigma_panics() {
    let op = Bilateral {
        radius: 1,
        sigma_color: 0.0,
        sigma_space: 1.0,
    };
    let _ = op.run_cpu(&[0], 1, 1, GpuChannels::Gray);
}
