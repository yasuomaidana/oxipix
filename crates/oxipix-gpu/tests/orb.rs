//! ORB on a resident image equals `oxipix_imgproc::orb` keypoint for keypoint and byte for byte. Every test
//! that needs a device is skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma, RgbaImage};
use oxipix_gpu::orb::{OrbGpuError, detect_and_compute};
use oxipix_gpu::{GpuContext, GpuError, ResizeExact};
use oxipix_imgproc::orb::{OrbError, OrbParams, OrbScore, orb_detect_and_compute_masked};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

/// A cheap hash of `n`, enough to scatter pixels.
fn mix(n: u32) -> u32 {
    let a = n.wrapping_mul(0x85eb_ca77).rotate_left(13);
    (a ^ (a >> 7)).wrapping_mul(0xc2b2_ae3d) ^ n.rotate_right(5)
}

/// Rectangles of random size and level over a gradient: corners of every strength.
fn scene(w: u32, h: u32, seed: u32) -> GrayImage {
    let mut image = GrayImage::from_fn(w, h, |x, y| Luma([(64 + ((x + 2 * y) / 8) % 64) as u8]));
    for i in 0..300u32 {
        let r = |j: u32| mix(seed.wrapping_mul(7919).wrapping_add(i * 8 + j));
        let (left, top) = (r(0) % w, r(1) % h);
        let (right, bottom) = (left + 4 + r(2) % 37, top + 4 + r(3) % 37);
        let level = Luma([(r(4) % 256) as u8]);
        for y in top..bottom.min(h) {
            (left..right.min(w)).for_each(|x| image.put_pixel(x, y, level));
        }
    }
    for (i, p) in image.pixels_mut().enumerate() {
        p.0[0] = p.0[0].saturating_add((mix(seed ^ i as u32) % 5) as u8);
    }
    image
}

fn noise(w: u32, h: u32, seed: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| Luma([(mix(seed + y * w + x) >> 24) as u8]))
}

fn assert_same(ctx: &GpuContext, image: &GrayImage, mask: Option<&GrayImage>, params: &OrbParams) {
    let resident = ctx.upload(image).unwrap();
    let got = detect_and_compute(ctx, &resident, mask, params).unwrap();
    let want = orb_detect_and_compute_masked(image, mask, params).unwrap();
    assert_eq!(got.0, want.0, "keypoints");
    assert_eq!(got.1, want.1, "descriptors");
}

fn with(change: impl Fn(&mut OrbParams)) -> OrbParams {
    let mut params = OrbParams::default();
    change(&mut params);
    params
}

#[rstest]
#[case::default(with(|_| {}))]
#[case::fast_score(with(|p| p.score = OrbScore::Fast))]
#[case::upscaled_levels(with(|p| p.first_level = 2))]
#[case::many_keypoints(with(|p| p.n_features = 3000))]
#[case::few_keypoints(with(|p| p.n_features = 7))]
#[case::small_patch_no_border(with(|p| { p.patch_size = 9; p.edge_threshold = 0; }))]
#[case::large_patch(with(|p| { p.patch_size = 41; p.edge_threshold = 45; }))]
#[case::coarse_scale(with(|p| { p.scale_factor = 2.0; p.n_levels = 12; p.fast_threshold = 5; }))]
fn gpu_equals_cpu(context: Option<GpuContext>, #[case] params: OrbParams) {
    let Some(ctx) = context else { return };
    assert_same(&ctx, &scene(317, 243, 3), None, &params);
    assert_same(&ctx, &noise(130, 101, 4), None, &params);
}

#[rstest]
fn a_mask_and_tiny_pictures_work(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let params = OrbParams::default();
    let mask = GrayImage::from_fn(300, 200, |x, y| Luma([u8::from(x + y < 260)]));
    assert_same(&ctx, &scene(300, 200, 9), Some(&mask), &params);
    for (w, h) in [(1, 1), (6, 40), (62, 62), (64, 64)] {
        assert_same(&ctx, &noise(w, h, 1), None, &params);
    }
}

/// The picture stays on the GPU: an operation runs before ORB with no readback of pixels in between.
#[rstest]
fn orb_follows_a_chain(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let image = scene(400, 300, 5);
    let shrink = ResizeExact {
        width: 320,
        height: 240,
    };
    let resident = ctx.chain().then(shrink).run(&ctx.upload(&image).unwrap());
    let got = detect_and_compute(&ctx, &resident.unwrap(), None, &OrbParams::default()).unwrap();
    let small = oxipix_imgproc::geometry::resize::resize(
        &image,
        320,
        240,
        oxipix_imgproc::geometry::resize::ResizeCompat::Exact,
    );
    let want = orb_detect_and_compute_masked(&small, None, &OrbParams::default()).unwrap();
    assert!(!want.0.is_empty());
    assert_eq!(got, want);
}

#[rstest]
fn bad_inputs_are_refused(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let grey = ctx.upload(&scene(80, 80, 1)).unwrap();
    let params = with(|p| p.wta_k = 3);
    assert!(matches!(
        detect_and_compute(&ctx, &grey, None, &params),
        Err(OrbGpuError::Params(OrbError::UnsupportedWtaK(3)))
    ));
    let mask = GrayImage::new(3, 3);
    assert!(matches!(
        detect_and_compute(&ctx, &grey, Some(&mask), &OrbParams::default()),
        Err(OrbGpuError::Params(OrbError::MaskSize))
    ));
    let huge = with(|p| p.patch_size = 40_000);
    assert!(matches!(
        detect_and_compute(&ctx, &grey, None, &huge),
        Err(OrbGpuError::Params(OrbError::InvalidPatchSize(40_000)))
    ));
    let colour = ctx.upload(&RgbaImage::new(8, 8)).unwrap();
    assert!(matches!(
        detect_and_compute(&ctx, &colour, None, &OrbParams::default()),
        Err(OrbGpuError::Gpu(GpuError::UnsupportedChannels(_)))
    ));
    let other = GpuContext::new().unwrap();
    assert!(matches!(
        detect_and_compute(&other, &grey, None, &OrbParams::default()),
        Err(OrbGpuError::Gpu(GpuError::ForeignImage))
    ));
}
