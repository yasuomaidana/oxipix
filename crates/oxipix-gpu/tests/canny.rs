//! The resident Canny against its CPU twin, on every byte. Skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma};
use oxipix_gpu::{Canny, GaussianBlur, GpuContext};
use oxipix_gpu::{GpuChannels, GpuError, GpuOp};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

fn noise(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        let mixed = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503_551))
            .wrapping_mul(2_246_822_519);
        Luma([(mixed >> 24) as u8])
    })
}

/// A faint disc with a bright patch on its left: its outline is one weak edge through many workgroups, strong only
/// at the patch, so that the hysteresis has to follow it all the way round.
fn disc(width: u32, height: u32) -> GrayImage {
    let (cx, cy) = (width as i64 / 2, height as i64 / 2);
    let radius = cx.min(cy) - 3;
    GrayImage::from_fn(width, height, |x, y| {
        let (dx, dy) = (i64::from(x) - cx, i64::from(y) - cy);
        let inside = dx * dx + dy * dy < radius * radius;
        let patch = dx < 4 - radius && dy.abs() < 4;
        Luma([match (inside, patch) {
            (true, true) => 255,
            (true, false) => 60,
            _ => 0,
        }])
    })
}

/// The edge map of the chain and of the CPU twins of its operations.
fn both(ctx: &GpuContext, picture: &GrayImage, op: Canny) -> (GrayImage, GrayImage) {
    let out = ctx.chain().then(op).run(&ctx.upload(picture).unwrap());
    let (width, height) = picture.dimensions();
    let twin = op.run_cpu(picture.as_raw(), width, height, GpuChannels::Gray);
    (
        out.unwrap().download::<Luma<u8>>().unwrap(),
        GrayImage::from_raw(width, height, twin.unwrap()).unwrap(),
    )
}

#[rstest]
fn edges_equal_the_twin(
    context: Option<GpuContext>,
    #[values((1, 1), (2, 9), (3, 3), (5, 70), (64, 16), (65, 17), (131, 3), (259, 137))] size: (
        u32,
        u32,
    ),
    #[values((0.0, 0.0), (50.0, 150.0), (400.0, 300.0), (600.5, 1000.0))] thresholds: (f32, f32),
) {
    let Some(ctx) = context else { return };
    let (low, high) = thresholds;
    let (gpu, cpu) = both(&ctx, &noise(size.0, size.1), Canny { low, high });
    assert_eq!(gpu, cpu);
}

#[rstest]
fn odd_thresholds_equal_the_twin(
    context: Option<GpuContext>,
    #[values(
        (f32::NAN, f32::NAN),
        (f32::NAN, 200.0),
        (-1.0, f32::INFINITY),
        (1442.0, 1443.5),
    )]
    thresholds: (f32, f32),
) {
    let Some(ctx) = context else { return };
    let (low, high) = thresholds;
    let (gpu, cpu) = both(&ctx, &noise(97, 61), Canny { low, high });
    assert_eq!(gpu, cpu);
}

#[rstest]
fn a_long_weak_edge_is_followed_to_its_end(
    context: Option<GpuContext>,
    #[values((64, 48), (300, 200), (641, 479))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let picture = disc(size.0, size.1);
    let op = Canny {
        low: 100.0,
        high: 700.0,
    };
    let (gpu, cpu) = both(&ctx, &picture, op);
    assert_eq!(gpu, cpu);
    let edges = cpu.iter().filter(|v| **v > 0).count();
    // More than three quarters of a circle of that radius.
    let around = 5 * size.0.min(size.1) / 2;
    assert!(
        edges > around as usize,
        "the edge goes round the disc: {edges}"
    );
}

/// The chain the CPU `canny::canny` stands for.
#[rstest]
fn blur_then_canny_equals_the_cpu_canny(
    context: Option<GpuContext>,
    #[values((67, 45), (320, 240))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let picture = noise(size.0, size.1);
    let out = ctx
        .chain()
        .then(GaussianBlur::new(1.4))
        .then(Canny {
            low: 20.0,
            high: 60.0,
        })
        .run(&ctx.upload(&picture).unwrap());
    assert_eq!(
        out.unwrap().download::<Luma<u8>>().unwrap(),
        oxipix_imgproc::canny::canny(&picture, 20.0, 60.0)
    );
}

#[rstest]
fn colour_pictures_are_refused(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let colour = ctx.upload(&image::RgbaImage::new(8, 8)).unwrap();
    let refused = ctx
        .chain()
        .then(Canny {
            low: 1.0,
            high: 2.0,
        })
        .run(&colour);
    assert!(matches!(
        refused,
        Err(GpuError::UnsupportedChannels(GpuChannels::Rgba))
    ));
}
