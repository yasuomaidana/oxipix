//! Chains of operations: parity of every operation with its CPU twin, shapes, buffer reuse and errors.
//! Every test that needs a device is skipped when there is no GPU adapter.

use image::{GrayImage, Rgba, RgbaImage};
#[cfg(feature = "imgproc")]
use oxipix_gpu::ResizeExact;
use oxipix_gpu::{
    Convolve3x3, GpuChannels, GpuContext, GpuError, GpuImage, GpuOp, WarpPerspective,
};
use rstest::{fixture, rstest};

const SHARPEN: Convolve3x3 = Convolve3x3 {
    kernel: [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0],
};
const SHRINK: WarpPerspective = WarpPerspective {
    inv_h: [1.4, 0.05, 1.0, -0.02, 1.3, 2.0, 0.0004, 0.0002, 1.0],
    width: 40,
    height: 30,
};

/// A context of its own, so that no other test touches its pool.
#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

#[fixture]
fn picture() -> RgbaImage {
    RgbaImage::from_fn(67, 45, |x, y| {
        Rgba([(x * 3) as u8, (y * 5) as u8, ((x + y) % 31) as u8, 200])
    })
}

fn pixels(image: &GpuImage) -> Vec<u8> {
    image.download::<Rgba<u8>>().unwrap().into_raw()
}

fn twin(op: &dyn GpuOp, input: &[u8], size: (u32, u32)) -> Vec<u8> {
    op.run_cpu(input, size.0, size.1, GpuChannels::Rgba)
        .unwrap()
}

/// Float rounding may differ by `tolerance`, and may disagree on whether a sample exactly on the source
/// boundary is inside: at most one pixel in 200 may differ more.
fn assert_close(got: &[u8], want: &[u8], tolerance: u8) {
    assert_eq!(got.len(), want.len());
    let off = got
        .as_chunks::<4>()
        .0
        .iter()
        .zip(want.as_chunks::<4>().0)
        .filter(|(a, b)| a.iter().zip(*b).any(|(x, y)| x.abs_diff(*y) > tolerance))
        .count();
    assert!(off * 200 <= got.len() / 4, "{off} pixels differ");
}

fn assert_parity(ctx: &GpuContext, picture: &RgbaImage, op: impl GpuOp + Copy + 'static) {
    let input = ctx.upload(picture).unwrap();
    let out = ctx.chain().then(op).run(&input).unwrap();
    let (w, h) = picture.dimensions();
    assert_eq!((out.width(), out.height()), op.output_size(w, h));
    assert_eq!(Some(out.channels()), op.output_channels(input.channels()));
    assert_close(&pixels(&out), &twin(&op, picture.as_raw(), (w, h)), 2);
}

#[rstest]
fn convolution_matches_its_twin(context: Option<GpuContext>, picture: RgbaImage) {
    let Some(ctx) = context else { return };
    assert_parity(&ctx, &picture, SHARPEN);
}

#[rstest]
fn warp_matches_its_twin(context: Option<GpuContext>, picture: RgbaImage) {
    let Some(ctx) = context else { return };
    assert_parity(&ctx, &picture, SHRINK);
}

#[cfg(feature = "imgproc")]
#[rstest]
fn undistort_matches_its_twin(context: Option<GpuContext>, picture: RgbaImage) {
    use oxipix_imgproc::undistort::{Distortion, Intrinsics};
    let Some(ctx) = context else { return };
    let op = oxipix_gpu::Undistort {
        intrinsics: Intrinsics::from_fov(67, 45, 1.1),
        distortion: Distortion::barrel(0.15),
    };
    assert_parity(&ctx, &picture, op);
}

#[rstest]
fn every_intermediate_of_a_size_changing_chain_is_kept(
    context: Option<GpuContext>,
    picture: RgbaImage,
) {
    let Some(ctx) = context else { return };
    let input = ctx.upload(&picture).unwrap();
    let chain = ctx.chain().then(SHARPEN).then(SHRINK).then(SHARPEN);
    let all = chain.run_keep_all(&input).unwrap();
    let sizes: Vec<_> = all.iter().map(|i| (i.width(), i.height())).collect();
    assert_eq!(sizes, [(67, 45), (40, 30), (40, 30)]);

    let first = twin(&SHARPEN, picture.as_raw(), (67, 45));
    assert_close(&pixels(&all[0]), &first, 1);
    // Each later step is compared with its twin run on what the GPU gave it, so errors do not accumulate.
    let second = twin(&SHRINK, &pixels(&all[0]), (67, 45));
    assert_close(&pixels(&all[1]), &second, 2);
    let third = twin(&SHARPEN, &pixels(&all[1]), (40, 30));
    assert_close(&pixels(&all[2]), &third, 1);

    assert_eq!(pixels(&chain.run(&input).unwrap()), pixels(&all[2]));
    assert_eq!(pixels(&input), *picture.as_raw());
}

#[rstest]
fn a_long_chain_reuses_two_buffers(context: Option<GpuContext>, picture: RgbaImage) {
    let Some(ctx) = context else { return };
    let input = ctx.upload(&picture).unwrap();
    let keep = Convolve3x3 {
        kernel: [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    };
    let chain = (0..7).fold(ctx.chain(), |chain, _| chain.then(keep));
    let before = ctx.pool_stats().created;
    let out = chain.run(&input).unwrap();
    // Two pictures and at most two uniform sizes per step.
    assert!(ctx.pool_stats().created - before <= 2 + 2 * 7);
    assert_eq!(pixels(&out), *picture.as_raw());
}

#[rstest]
fn an_empty_chain_copies_its_input(context: Option<GpuContext>, picture: RgbaImage) {
    let Some(ctx) = context else { return };
    let input = ctx.upload(&picture).unwrap();
    let copy = ctx.chain().run(&input).unwrap();
    drop(input);
    assert_eq!(pixels(&copy), *picture.as_raw());
    assert!(ctx.chain().run_keep_all(&copy).unwrap().is_empty());
    let empty = ctx.create_image(0, 3, GpuChannels::Gray).unwrap();
    assert_eq!(ctx.chain().run(&empty).unwrap().height(), 3);
}

#[rstest]
fn chains_reject_what_they_cannot_run(context: Option<GpuContext>, picture: RgbaImage) {
    let Some(ctx) = context else { return };
    let Ok(other) = pollster::block_on(GpuContext::new_async()) else {
        eprintln!("skipped: no GPU adapter");
        return;
    };
    let foreign = other.upload(&picture).unwrap();
    for chain in [ctx.chain(), ctx.chain().then(SHARPEN)] {
        assert!(matches!(chain.run(&foreign), Err(GpuError::ForeignImage)));
        assert!(matches!(
            chain.run_keep_all(&foreign),
            Err(GpuError::ForeignImage)
        ));
    }

    let sharpen = ctx.chain().then(SHARPEN);
    let grey = ctx.upload(&GrayImage::new(8, 8)).unwrap();
    assert!(matches!(
        sharpen.run(&grey),
        Err(GpuError::UnsupportedChannels(GpuChannels::Gray))
    ));
    let empty = ctx.create_image(0, 4, GpuChannels::Rgba).unwrap();
    assert!(matches!(
        sharpen.run(&empty),
        Err(GpuError::InvalidInput { width: 0, .. })
    ));
}

#[rstest]
#[case::no_width(0, 4)]
#[case::too_large(1 << 20, 1 << 20)]
fn impossible_results_are_errors(
    context: Option<GpuContext>,
    picture: RgbaImage,
    #[case] width: u32,
    #[case] height: u32,
) {
    let Some(ctx) = context else { return };
    let input = ctx.upload(&picture).unwrap();
    let warp = WarpPerspective {
        width,
        height,
        ..SHRINK
    };
    let result = ctx.chain().then(SHARPEN).then(warp).run(&input);
    assert!(matches!(
        result,
        Err(GpuError::InvalidInput { .. } | GpuError::TooLarge(_))
    ));
}

#[rstest]
#[case::grey(GpuChannels::Gray, 16)]
#[case::short(GpuChannels::Rgba, 15)]
#[case::empty(GpuChannels::Rgba, 0)]
fn twins_check_their_input(#[case] channels: GpuChannels, #[case] len: usize) {
    let side = u32::from(len > 0) * 2;
    assert!(
        SHARPEN
            .run_cpu(&vec![0; len], side, side, channels)
            .is_err()
    );
}

#[cfg(feature = "imgproc")]
fn assert_twin_is(op: impl GpuOp, picture: &RgbaImage, want: &[u8]) {
    let (w, h) = picture.dimensions();
    assert_eq!(
        op.run_cpu(picture.as_raw(), w, h, GpuChannels::Rgba)
            .unwrap(),
        want
    );
}

/// Runs without a GPU adapter: each twin is the very `cpu::` function the fallback uses.
#[rstest]
fn twins_match_the_cpu_functions(picture: RgbaImage) {
    let (w, h) = picture.dimensions();
    let raw = picture.as_raw();
    assert_eq!(
        twin(&SHARPEN, raw, (w, h)),
        oxipix_gpu::cpu::convolve3x3(raw, w, h, &SHARPEN.kernel)
    );
    assert_eq!(
        twin(&SHRINK, raw, (w, h)),
        oxipix_gpu::cpu::warp_perspective(raw, w, h, SHRINK.width, SHRINK.height, &SHRINK.inv_h)
    );
}

#[cfg(feature = "imgproc")]
#[rstest]
fn the_undistort_twin_matches_the_imgproc_kernel(picture: RgbaImage) {
    use oxipix_imgproc::undistort::{Distortion, Intrinsics, undistort};
    let (intrinsics, distortion) = (Intrinsics::from_fov(67, 45, 1.1), Distortion::barrel(0.15));
    let want = undistort(&picture, &intrinsics, &distortion).into_raw();
    assert_twin_is(
        oxipix_gpu::Undistort {
            intrinsics,
            distortion,
        },
        &picture,
        &want,
    );
}

/// A grey picture with a different value at nearly every pixel.
#[cfg(feature = "imgproc")]
fn grey(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        image::Luma([((x * 7 + y * 13) ^ (x * y)) as u8])
    })
}

/// The exact resize is all integer arithmetic, so the GPU must equal the CPU twin on every byte.
#[cfg(feature = "imgproc")]
#[rstest]
#[case((97, 61), (81, 51))]
#[case((64, 48), (32, 24))]
#[case((13, 9), (29, 17))]
#[case((1, 1), (6, 3))]
#[case((40, 30), (40, 30))]
#[case((640, 480), (533, 400))]
fn exact_resize_matches_its_twin(
    context: Option<GpuContext>,
    #[case] (sw, sh): (u32, u32),
    #[case] (width, height): (u32, u32),
) {
    let Some(ctx) = context else { return };
    let (picture, op) = (grey(sw, sh), ResizeExact { width, height });
    let out = ctx
        .chain()
        .then(op)
        .run(&ctx.upload(&picture).unwrap())
        .unwrap();
    assert_eq!(
        (out.width(), out.height(), out.channels()),
        (width, height, GpuChannels::Gray)
    );
    let want = op
        .run_cpu(picture.as_raw(), sw, sh, GpuChannels::Gray)
        .unwrap();
    assert_eq!(out.download::<image::Luma<u8>>().unwrap().into_raw(), want);
}

/// A pyramid is one submission in which every level reads the previous one.
#[cfg(feature = "imgproc")]
#[rstest]
fn exact_resize_builds_a_pyramid(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let sizes = [(83, 67), (69, 56), (58, 47)];
    let chain = sizes.iter().fold(ctx.chain(), |chain, &(width, height)| {
        chain.then(ResizeExact { width, height })
    });
    let levels = chain
        .run_keep_all(&ctx.upload(&grey(100, 80)).unwrap())
        .unwrap();
    let mut level = grey(100, 80).into_raw();
    let mut size = (100, 80);
    for (out, &(width, height)) in levels.iter().zip(&sizes) {
        level = ResizeExact { width, height }
            .run_cpu(&level, size.0, size.1, GpuChannels::Gray)
            .unwrap();
        size = (width, height);
        assert_eq!(out.download::<image::Luma<u8>>().unwrap().into_raw(), level);
    }
}
