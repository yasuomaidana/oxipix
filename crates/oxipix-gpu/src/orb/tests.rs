//! The shader's exact integer path, which a picture reaches only when a blurred value is close to a half: here
//! every sample takes it, with either rounding, and must give the CPU's bits.

use super::detect::Run;
use super::stage::Blur;
use crate::GpuContext;
use image::{GrayImage, Luma};
use oxipix_imgproc::orb::stages::{Plan, Sampler};
use oxipix_imgproc::orb::{OrbParams, blur_with};
use rstest::rstest;

fn noise(w: u32, h: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        let v = (y * w + x).wrapping_mul(0x9e37_79b1);
        Luma([((v ^ (v >> 15)).wrapping_mul(0x2c1b_3c6d) >> 24) as u8])
    })
}

#[rstest]
#[case(true, true)]
#[case(false, true)]
#[case(true, false)]
#[case(false, false)]
fn every_blurred_sample_equals_the_cpu(#[case] fused: bool, #[case] always_exact: bool) {
    let Ok(ctx) = GpuContext::new() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let image = noise(96, 80);
    let params = OrbParams {
        n_levels: 1,
        edge_threshold: 19,
        ..OrbParams::default()
    };
    let resident = ctx.upload(&image).unwrap();
    let plan = Plan::new(image.dimensions(), &params);
    let run = Run::new(&ctx, &resident, &plan, &params).unwrap();
    let keypoints =
        oxipix_imgproc::orb::orb_detect(&image, &params).expect("the parameters are accepted");
    assert!(!keypoints.is_empty());
    let blur = Blur {
        fused,
        always_exact,
    };
    let got = pollster::block_on(run.describe(&keypoints, blur)).unwrap();

    let smooth = blur_with(&image, fused);
    let sampler = Sampler::new(&params);
    let want: Vec<[u64; 4]> = keypoints
        .iter()
        .map(|k| {
            let mut offsets = [0u32; 512];
            let (x, y) = sampler.sample(k, 1.0, &mut offsets);
            let at = |i: usize| {
                let (dx, dy) = (offsets[i] as i16, (offsets[i] >> 16) as i16);
                let (x, y) = ((x + i32::from(dx)) as u32, (y + i32::from(dy)) as u32);
                smooth.get_pixel(x, y).0[0]
            };
            std::array::from_fn(|w| {
                (0..64).fold(0u64, |bits, b| {
                    let pair = w * 64 + b;
                    bits | u64::from(at(2 * pair) < at(2 * pair + 1)) << b
                })
            })
        })
        .collect();
    assert_eq!(got, want);
}
