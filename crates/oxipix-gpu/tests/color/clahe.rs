//! The resident CLAHE against its CPU twin, on every byte. Skipped when there is no GPU adapter.

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{Clahe, EqualizeHist, GaussianBlur, GpuChannels, GpuContext, GpuError, GpuOp};
use oxipix_imgproc::clahe::clahe;
use rstest::rstest;

/// Uneven content, a dark picture with few levels, and a ramp.
fn pictures(width: u32, height: u32) -> [GrayImage; 3] {
    [
        GrayImage::from_fn(width, height, |x, y| {
            Luma([((x * y) ^ (x * 89 + y * 151)).to_le_bytes()[0]])
        }),
        GrayImage::from_fn(width, height, |x, y| Luma([((x * x + y) % 40 + 30) as u8])),
        GrayImage::from_fn(width, height, |x, y| {
            Luma([((x + y) * 255 / (width + height).max(1)) as u8])
        }),
    ]
}

fn on_device(ctx: &GpuContext, op: Clahe, picture: &GrayImage) -> Vec<u8> {
    let out = ctx.chain().then(op).run(&ctx.upload(picture).unwrap());
    out.unwrap().download::<Luma<u8>>().unwrap().into_raw()
}

#[rstest]
fn equals_the_cpu(
    #[values((1, 1), (2, 3), (5, 1), (3, 40), (64, 64), (67, 53), (131, 3), (300, 200), (641, 479))]
    size: (u32, u32),
    #[values((8, 8), (1, 1), (3, 5), (7, 2), (50, 0))] tiles: (u32, u32),
    #[values(0.0, 0.5, 2.0, 40.0)] clip_limit: f32,
) {
    let Some(ctx) = GpuContext::global() else {
        return;
    };
    let op = Clahe { clip_limit, tiles };
    for picture in pictures(size.0, size.1) {
        let want = clahe(&picture, clip_limit, tiles).into_raw();
        let twin = op.run_cpu(picture.as_raw(), size.0, size.1, GpuChannels::Gray);
        assert_eq!(twin.unwrap(), want);
        assert_eq!(on_device(ctx, op, &picture), want);
    }
}

/// Tile sides that are not powers of two give blend weights that round, so the device has to round each product
/// and sum as the CPU does.
#[rstest]
fn rounded_blend_weights_equal_the_cpu(
    #[values(3, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 17, 30, 49, 101, 240)] side: u32,
) {
    let Some(ctx) = GpuContext::global() else {
        return;
    };
    let op = Clahe {
        clip_limit: 3.0,
        tiles: (6, 5),
    };
    for picture in pictures(6 * side, 5 * side) {
        let want = clahe(&picture, op.clip_limit, op.tiles).into_raw();
        assert_eq!(on_device(ctx, op, &picture), want, "side {side}");
    }
}

#[rstest]
fn a_large_picture_equals_the_cpu() {
    let Some(ctx) = GpuContext::global() else {
        return;
    };
    let picture = GrayImage::from_fn(1921, 1081, |x, y| {
        Luma([(((x * 7 + y * 3) ^ (x / 5)) % 251) as u8])
    });
    for tiles in [(8, 8), (13, 11), (200, 150)] {
        let op = Clahe {
            clip_limit: 2.0,
            tiles,
        };
        let want = clahe(&picture, 2.0, tiles).into_raw();
        assert_eq!(on_device(ctx, op, &picture), want, "{tiles:?}");
    }
}

/// CLAHE, blur, equalise and CLAHE again in one submission: every run counts anew, and the later operations read
/// the picture the earlier ones left, padding included.
#[rstest]
fn chains_without_a_readback() {
    let Some(ctx) = GpuContext::global() else {
        return;
    };
    let first = Clahe {
        clip_limit: 2.0,
        tiles: (8, 8),
    };
    let last = Clahe {
        clip_limit: 0.0,
        tiles: (3, 2),
    };
    let blur = GaussianBlur::new(1.0);
    let ops: [&dyn GpuOp; 4] = [&first, &blur, &EqualizeHist, &last];
    let chain = ctx
        .chain()
        .then(first)
        .then(blur)
        .then(EqualizeHist)
        .then(last);
    for picture in pictures(65, 33) {
        let mut want = picture.as_raw().clone();
        for step in ops {
            want = step.run_cpu(&want, 65, 33, GpuChannels::Gray).unwrap();
        }
        let out = chain.run(&ctx.upload(&picture).unwrap()).unwrap();
        assert_eq!(out.download::<Luma<u8>>().unwrap().into_raw(), want);
    }
}

#[rstest]
fn colour_pictures_and_oversized_grids_are_rejected() {
    let Some(ctx) = GpuContext::global() else {
        return;
    };
    let op = Clahe {
        clip_limit: 2.0,
        tiles: (8, 8),
    };
    let colour = RgbaImage::from_pixel(4, 4, Rgba([1, 2, 3, 4]));
    let out = ctx.chain().then(op).run(&ctx.upload(&colour).unwrap());
    assert!(matches!(out, Err(GpuError::UnsupportedChannels(_))));
    // One tile per pixel of a large picture needs a table of 1 KiB per pixel.
    let large = GrayImage::new(1024, 1024);
    let op = Clahe {
        clip_limit: 2.0,
        tiles: (1024, 1024),
    };
    let out = ctx.chain().then(op).run(&ctx.upload(&large).unwrap());
    assert!(matches!(out, Err(GpuError::TooLarge(_))));
}
