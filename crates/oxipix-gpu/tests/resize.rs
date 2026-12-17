//! `Resize` on the GPU equals `resize(.., ResizeCompat::Portable)` byte for byte.
//! Every test that needs a device is skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{GpuChannels, GpuContext, GpuOp, Resize};
use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

fn grey(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        Luma([(x * x * 37 + y * 11 + 5) as u8])
    })
}

fn colour(width: u32, height: u32) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        Rgba([(x * 3) as u8, (y * 5 + x) as u8, ((x * y) % 251) as u8, 200])
    })
}

#[rstest]
fn grey_pictures_equal_the_cpu(
    context: Option<GpuContext>,
    #[values((97, 61), (64, 48), (13, 9), (1, 1), (40, 30), (451, 300))] from: (u32, u32),
    #[values((81, 51), (32, 24), (29, 17), (6, 3), (40, 30), (225, 150), (1, 7))] to: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let picture = grey(from.0, from.1);
    let op = Resize {
        width: to.0,
        height: to.1,
    };
    let out = ctx
        .chain()
        .then(op)
        .run(&ctx.upload(&picture).unwrap())
        .unwrap();
    let want = resize(&picture, to.0, to.1, ResizeCompat::Portable);
    assert_eq!(out.download::<Luma<u8>>().unwrap(), want);
}

#[rstest]
fn colour_pictures_and_chains_equal_the_cpu(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = colour(67, 45);
    let out = ctx
        .chain()
        .then(Resize {
            width: 101,
            height: 70,
        })
        .then(Resize {
            width: 50,
            height: 33,
        })
        .run(&ctx.upload(&picture).unwrap())
        .unwrap();
    let step = resize(&picture, 101, 70, ResizeCompat::Portable);
    assert_eq!(
        out.download::<Rgba<u8>>().unwrap(),
        resize(&step, 50, 33, ResizeCompat::Portable)
    );
}

#[rstest]
fn the_cpu_twin_equals_the_cpu_kernel() {
    let picture = colour(33, 21);
    let twin = Resize {
        width: 20,
        height: 40,
    }
    .run_cpu(picture.as_raw(), 33, 21, GpuChannels::Rgba)
    .unwrap();
    assert_eq!(
        twin,
        resize(&picture, 20, 40, ResizeCompat::Portable).into_raw()
    );
}
