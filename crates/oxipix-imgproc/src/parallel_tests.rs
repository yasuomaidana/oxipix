//! The parallel and the sequential path of every banded kernel must give identical results.

use super::geometry::resize::{ResizeCompat, resize as resized, resize_area};
use super::threshold::{HsvRange, adaptive_threshold, in_range_hsv};
use super::undistort::{Distortion, Intrinsics};
use super::{bilateral, blur, filter2d, median, pyramid, sharpen, undistort, warp};
use crate::rows::with_min_elements;
use crate::testing::noise;
use image::{GrayImage, Rgb, RgbImage};
use rstest::rstest;

type Kernel = fn(&RgbImage) -> Vec<u8>;

/// A colour picture with different content in every channel.
fn picture() -> RgbImage {
    let grey = noise(97, 61, 11);
    RgbImage::from_fn(97, 61, |x, y| {
        let v = grey.get_pixel(x, y).0[0];
        Rgb([v, v.wrapping_mul(3), 255 - v])
    })
}

fn gaussian(image: &RgbImage) -> Vec<u8> {
    blur::gaussian_blur(image, 1.4).into_raw()
}

fn boxed(image: &RgbImage) -> Vec<u8> {
    blur::box_blur(image, 3).into_raw()
}

fn pyr(image: &RgbImage) -> Vec<u8> {
    pyramid::pyr_down(image).into_raw()
}

fn pyr_enlarged(image: &RgbImage) -> Vec<u8> {
    pyramid::pyr_up(image).into_raw()
}

fn hsv_range(image: &RgbImage) -> Vec<u8> {
    let range = HsvRange {
        hue_low: 200,
        hue_high: 90,
        saturation: 60,
        value: 40,
    };
    in_range_hsv(image, &[range]).into_raw()
}

fn median_small(image: &RgbImage) -> Vec<u8> {
    median::median_blur(image, 1).into_raw()
}

fn median_large(image: &RgbImage) -> Vec<u8> {
    median::median_blur(image, 2).into_raw()
}

fn bilateral_rgb(image: &RgbImage) -> Vec<u8> {
    bilateral::bilateral_filter(image, 2, 30.0, 2.0).into_raw()
}

fn affine(image: &RgbImage) -> Vec<u8> {
    warp::warp_affine(image, &[0.9, -0.2, 7.0, 0.2, 0.9, -3.0], (120, 70)).into_raw()
}

fn perspective(image: &RgbImage) -> Vec<u8> {
    warp::warp_perspective(
        image,
        &[1.0, 0.05, 2.0, 0.0, 1.0, 1.0, 0.0005, 0.0, 1.0],
        (90, 60),
    )
    .into_raw()
}

fn remapped(image: &RgbImage) -> Vec<u8> {
    let map: Vec<(f32, f32)> = (0..60u16)
        .flat_map(|y| {
            (0..90u16).map(move |x| (f32::from(x) * 1.1 - 2.5, f32::from(y) * 0.9 + 1.25))
        })
        .collect();
    warp::remap(image, &map, (90, 60)).into_raw()
}

fn convolution(image: &RgbImage) -> Vec<u8> {
    filter2d::filter2d(image, &[1.0 / 9.0; 9], 3).into_raw()
}

fn lens(image: &RgbImage) -> Vec<u8> {
    let camera = Intrinsics::from_fov(97, 61, 1.1);
    let distortion = Distortion {
        k1: 0.15,
        k2: -0.03,
        p1: 0.002,
        p2: -0.001,
        k3: 0.0,
    };
    undistort::undistort(image, &camera, &distortion).into_raw()
}

fn kleidi_down(image: &RgbImage) -> Vec<u8> {
    resized(image, 70, 43, ResizeCompat::KleidiCv).into_raw()
}

fn kleidi_up(image: &RgbImage) -> Vec<u8> {
    resized(image, 150, 90, ResizeCompat::KleidiCv).into_raw()
}

fn portable_down(image: &RgbImage) -> Vec<u8> {
    resized(image, 70, 43, ResizeCompat::Portable).into_raw()
}

fn portable_up(image: &RgbImage) -> Vec<u8> {
    resized(image, 150, 90, ResizeCompat::Portable).into_raw()
}

fn exact_down(image: &RgbImage) -> Vec<u8> {
    resized(image, 70, 43, ResizeCompat::Exact).into_raw()
}

fn exact_up(image: &RgbImage) -> Vec<u8> {
    resized(image, 150, 90, ResizeCompat::Exact).into_raw()
}

fn area_whole(image: &RgbImage) -> Vec<u8> {
    let page = image::imageops::crop_imm(image, 0, 0, 96, 60).to_image();
    resize_area(&page, 32, 15).into_raw()
}

#[cfg(feature = "parallel")]
fn area_half(image: &RgbImage) -> Vec<u8> {
    resize_area(image, image.width() / 2, image.height() / 2).into_raw()
}

fn area_fractional(image: &RgbImage) -> Vec<u8> {
    resize_area(image, 70, 43).into_raw()
}

fn area_up(image: &RgbImage) -> Vec<u8> {
    resize_area(image, 70, 90).into_raw()
}

fn carotene_down(image: &RgbImage) -> Vec<u8> {
    let grey = image::DynamicImage::ImageRgb8(image.clone()).into_luma8();
    resized(&grey, 30, 20, ResizeCompat::KleidiCv).into_raw()
}

fn unsharp(image: &RgbImage) -> Vec<u8> {
    sharpen::unsharp_mask(image, 1.3, 1.5, 2).into_raw()
}

fn laplacian(image: &RgbImage) -> Vec<u8> {
    let grey = image::DynamicImage::ImageRgb8(image.clone()).into_luma8();
    sharpen::laplacian_sharpen(&grey, 1.0).into_raw()
}

fn adaptive(image: &RgbImage) -> Vec<u8> {
    let grey = image::DynamicImage::ImageRgb8(image.clone()).into_luma8();
    adaptive_threshold(&grey, 7, 2.0).into_raw()
}

#[rstest]
#[case(gaussian)]
#[case(boxed)]
#[case(pyr)]
#[case(pyr_enlarged)]
#[case(median_small)]
#[case(median_large)]
#[case(bilateral_rgb)]
#[case(affine)]
#[case(perspective)]
#[case(remapped)]
#[case(convolution)]
#[case(lens)]
#[case(kleidi_down)]
#[case(kleidi_up)]
#[case(portable_down)]
#[case(portable_up)]
#[case(exact_down)]
#[case(exact_up)]
#[case(area_whole)]
#[case(area_fractional)]
#[case(area_up)]
#[case(carotene_down)]
#[case(unsharp)]
#[case(laplacian)]
#[case(hsv_range)]
#[case(adaptive)]
fn forced_parallel_equals_forced_sequential(#[case] kernel: Kernel) {
    let image = picture();
    let sequential = with_min_elements(usize::MAX, || kernel(&image));
    let parallel = with_min_elements(0, || kernel(&image));
    assert_eq!(sequential, parallel);
    assert!(!sequential.is_empty());
}

#[test]
fn grey_pictures_agree_too() {
    let grey: GrayImage = noise(70, 50, 5);
    let run = |min| with_min_elements(min, || blur::gaussian_blur(&grey, 1.1).into_raw());
    assert_eq!(run(usize::MAX), run(0));
}

/// A pool of one thread hands every kernel all rows at once; the bytes stay the same.
#[cfg(feature = "parallel")]
#[rstest]
#[case(kleidi_down)]
#[case(kleidi_up)]
#[case(portable_down)]
#[case(exact_up)]
#[case(area_half)]
#[case(area_whole)]
#[case(area_fractional)]
#[case(area_up)]
#[case(carotene_down)]
fn a_pool_of_one_thread_gives_the_sequential_bytes(#[case] kernel: Kernel) {
    let image = picture();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
    let alone = pool.expect("a pool").install(|| kernel(&image));
    assert_eq!(alone, with_min_elements(usize::MAX, || kernel(&image)));
}

/// The FFT kernels band rows, columns and the peak search; every band must give the sequential answer exactly.
#[cfg(feature = "fft")]
#[rstest]
#[case(97, 61)]
#[case(64, 48)]
#[case(45, 31)]
#[case(160, 120)]
fn fft_kernels_agree_exactly(#[case] w: u32, #[case] h: u32) {
    use super::{phase, template};
    let (a, b) = (noise(w, h, 3), noise(w, h, 4));
    let shift = |min| with_min_elements(min, || phase::phase_correlate(&a, &b).unwrap());
    assert_eq!(shift(usize::MAX), shift(0));
    let patch = image::imageops::crop_imm(&a, 5, 7, w / 3, h / 4).to_image();
    for method in [template::Method::Sse, template::Method::CcorrNormalized] {
        let scores = |min| {
            with_min_elements(min, || {
                template::match_template(&a, &patch, method).unwrap()
            })
        };
        assert_eq!(scores(usize::MAX).into_raw(), scores(0).into_raw());
    }
}

/// Resize over many shapes (widths below 16, one row or column, odd sizes, scales 1/3 to 3, 1 and 4 channels, every
/// mode): the banded and striped paths must equal the sequential one byte for byte.
#[test]
fn resize_agrees_on_many_shapes() {
    use image::{GrayImage, RgbaImage};
    let widths = [1, 40, 5, 15, 17, 33, 100, 257];
    let heights = [40, 1, 7, 9, 17, 31, 75, 129];
    let shapes = widths.into_iter().zip(heights);
    let scales = [(1, 3), (1, 2), (3, 4), (3, 2), (2, 1), (3, 1)];
    let modes = [
        ResizeCompat::KleidiCv,
        ResizeCompat::Portable,
        ResizeCompat::Exact,
    ];
    for (w, h) in shapes {
        let (grey, rgba) = (
            GrayImage::from_raw(w, h, noise(w, h, 21).into_raw()).unwrap(),
            RgbaImage::from_fn(w, h, |x, y| {
                let v = noise(w, h, 22).get_pixel(x, y).0[0];
                image::Rgba([v, v.wrapping_mul(5), 255 - v, v ^ 0x5a])
            }),
        );
        for (n, d) in scales {
            let (dw, dh) = ((w * n / d).max(1), (h * n / d).max(1));
            for compat in modes {
                let run = |min| {
                    with_min_elements(min, || {
                        (
                            resized(&grey, dw, dh, compat).into_raw(),
                            resized(&rgba, dw, dh, compat).into_raw(),
                        )
                    })
                };
                assert_eq!(run(usize::MAX), run(0), "{w}x{h} -> {dw}x{dh} {compat:?}");
            }
        }
    }
}

/// Outputs past the 48 stripes of 32 KB, whose stripes are several rows (the last one fewer): equal to the
/// sequential path byte for byte, for an enlargement and a shrink in every mode.
#[test]
fn resize_agrees_past_the_stripe_cap() {
    use image::{GrayImage, RgbaImage};
    let grey = GrayImage::from_raw(811, 409, noise(811, 409, 23).into_raw()).unwrap();
    let rgba = RgbaImage::from_fn(1402, 1202, |x, y| {
        let v = (x * 7 + y * 13) as u8;
        image::Rgba([v, v.wrapping_mul(5), 255 - v, v ^ 0x5a])
    });
    for compat in [
        ResizeCompat::KleidiCv,
        ResizeCompat::Portable,
        ResizeCompat::Exact,
    ] {
        let run = |min| {
            with_min_elements(min, || {
                (
                    resized(&grey, 1622, 1023, compat).into_raw(),
                    resized(&rgba, 701, 601, compat).into_raw(),
                )
            })
        };
        assert_eq!(run(usize::MAX), run(0), "{compat:?}");
    }
}
