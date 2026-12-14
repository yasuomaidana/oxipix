//! Context creation, resident images and buffer pooling through the public API.
//! Every test is skipped when there is no GPU adapter.

use image::{GrayImage, ImageBuffer, Luma, Rgba, RgbaImage};
use oxipix_gpu::{GpuChannels, GpuContext, GpuError, PoolStats};
use rstest::{fixture, rstest};

const KERNEL: [f32; 9] = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];

/// A context of its own, so that no other test touches its pool.
#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

#[rstest]
fn blocking_and_async_constructors_agree(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let blocking = GpuContext::new().unwrap();
    assert_eq!(ctx.adapter_name(), blocking.adapter_name());
    assert_eq!(ctx.pool_stats(), PoolStats::default());
}

#[rstest]
fn grey_images_of_every_row_padding_round_trip(
    context: Option<GpuContext>,
    #[values(1, 2, 3, 4, 5, 31, 640)] width: u32,
) {
    let Some(ctx) = context else { return };
    let img = GrayImage::from_fn(width, 5, |x, y| Luma([(x * 3 + y * 11) as u8]));
    let resident = ctx.upload(&img).unwrap();
    assert_eq!(resident.words_per_row(), width.div_ceil(4));
    assert_eq!(resident.download::<Luma<u8>>().unwrap(), img);
}

#[rstest]
fn rgba_images_and_borrowed_containers_round_trip(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let img = RgbaImage::from_fn(13, 7, |x, y| Rgba([x as u8, y as u8, 7, 200]));
    // A container longer than the picture: only the picture is uploaded.
    let mut raw = img.as_raw().clone();
    raw.extend([9; 8]);
    let view: ImageBuffer<Rgba<u8>, &[u8]> = ImageBuffer::from_raw(13, 7, &raw[..]).unwrap();
    let resident = ctx.upload(&view).unwrap();
    assert_eq!((resident.width(), resident.height()), (13, 7));
    assert_eq!(resident.channels().count(), 4);
    let back = pollster::block_on(resident.download_async::<Rgba<u8>>()).unwrap();
    assert_eq!(back, img);
    drop(ctx);
    assert_eq!(resident.download::<Rgba<u8>>().unwrap(), img);
}

#[rstest]
#[case(0, 0)]
#[case(0, 4)]
#[case(4, 0)]
fn empty_images_hold_no_buffer(
    context: Option<GpuContext>,
    #[case] width: u32,
    #[case] height: u32,
) {
    let Some(ctx) = context else { return };
    let resident = ctx.upload(&GrayImage::new(width, height)).unwrap();
    let back = resident.download::<Luma<u8>>().unwrap();
    assert_eq!(back.dimensions(), (width, height));
    assert_eq!(ctx.pool_stats().created, 0);
}

#[rstest]
fn oversized_images_and_grids_are_errors(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    for side in [1 << 16, u32::MAX] {
        assert!(matches!(
            ctx.create_image(side, side, GpuChannels::Rgba),
            Err(GpuError::TooLarge(_))
        ));
    }
    // Small enough to bind, too wide to dispatch.
    let wide = vec![0u8; 2_000_000 * 4];
    assert!(matches!(
        ctx.convolve3x3(&wide, 2_000_000, 1, &KERNEL),
        Err(GpuError::TooLarge(_))
    ));
    assert!(matches!(
        ctx.warp_perspective(&wide[..16], 2, 2, u32::MAX, u32::MAX, &KERNEL),
        Err(GpuError::TooLarge(_))
    ));
}

#[rstest]
fn repeated_operations_and_transfers_create_no_new_buffers(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let rgba = RgbaImage::from_pixel(33, 17, Rgba([10, 20, 30, 255]));
    let round = || {
        let out = ctx.convolve3x3(rgba.as_raw(), 33, 17, &KERNEL).unwrap();
        assert_eq!(&out, rgba.as_raw());
        let back = ctx.upload(&rgba).unwrap().download::<Rgba<u8>>().unwrap();
        assert_eq!(back, rgba);
    };
    round();
    let first = ctx.pool_stats();
    for _ in 0..3 {
        round();
    }
    let later = ctx.pool_stats();
    assert_eq!(later.created, first.created);
    assert!(later.reused > first.reused);
    assert_eq!(later.idle_buffers, first.idle_buffers);
    assert!(later.idle_bytes > 0);
    ctx.clear_pool();
    assert_eq!(ctx.pool_stats().idle_bytes, 0);
}

#[test]
fn round_trip_operations_run_on_the_shared_context() {
    let Some(shared) = GpuContext::global() else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let src = [90u8; 6 * 4 * 4];
    let unit = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    // Power-of-two focal lengths keep the border samples exactly inside the picture.
    let lens = shared.undistort(&src, 6, 4, &[4.0, 4.0, 0.0, 0.0], &[0.0; 5]);
    assert_eq!(lens.unwrap(), src);
    let warped = shared.warp_perspective(&src, 6, 4, 6, 4, &unit);
    assert_eq!(warped.unwrap(), src);
    let ops = [
        oxipix_gpu::ChainOp::Convolve(KERNEL),
        oxipix_gpu::ChainOp::Warp(unit),
    ];
    assert_eq!(shared.chain(&src, 6, 4, &ops).unwrap(), src);
    assert!(matches!(
        shared.convolve3x3(&src, 0, 4, &KERNEL),
        Err(GpuError::InvalidInput { width: 0, .. })
    ));
}
