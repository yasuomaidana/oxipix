//! `oxipix::imgproc` against `imageproc` on the sizes the rust-cv-guide benchmarks use.
//!
//! Run with `cargo bench --bench imgproc_vs_imageproc`. The pictures are pseudo-random, so the numbers do
//! not depend on image content; the guide's `comparisons/opencv` harness measures real photographs against
//! OpenCV 5.1.0.

use criterion::{Criterion, criterion_group, criterion_main};
use image::{GrayImage, Luma, Rgb, RgbImage};
use imageproc::edges::canny as ip_canny;
use imageproc::filter::{
    filter as ip_filter, gaussian_blur_f32, laplacian_filter, median_filter, separable_filter_equal,
};
use imageproc::gradients::horizontal_sobel;
use imageproc::kernel::Kernel;
use imageproc::morphology::{
    Mask, grayscale_close, grayscale_dilate, grayscale_erode, grayscale_open,
};
use imageproc::template_matching::{MatchTemplateMethod, match_template};
use oxipix::imgproc::features::{Pair, brief, fast};
use oxipix::imgproc::{
    bilateral, blur, canny, clahe, contours, equalize, filter2d, gradient, median, morph, pyramid,
    sharpen, template,
};
use std::hint::black_box;

/// A picture whose value at each pixel is a hash of its coordinates and `seed`.
fn noise(w: u32, h: u32, seed: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        let hash = (x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ seed)
            .wrapping_mul(0xC2B2_AE3D);
        Luma([(hash >> 24) as u8])
    })
}

fn bench(c: &mut Criterion) {
    let photo = noise(451, 300, 1);
    let rgb = RgbImage::from_fn(451, 300, |x, y| {
        Rgb([photo.get_pixel(x, y).0[0], (x % 251) as u8, (y % 241) as u8])
    });
    let coins = noise(303, 384, 2);
    let patch = image::imageops::crop_imm(&photo, 205, 100, 40, 40).to_image();

    let mut group = c.benchmark_group("template_matching_sse_451x300_40x40");
    group.bench_function("oxipix", |b| {
        b.iter(|| {
            template::match_template(black_box(&photo), black_box(&patch), template::Method::Sse)
        })
    });
    group.bench_function("imageproc", |b| {
        b.iter(|| {
            match_template(
                black_box(&photo),
                black_box(&patch),
                MatchTemplateMethod::SumOfSquaredErrors,
            )
        })
    });
    group.finish();

    let mut group = c.benchmark_group("median_5x5_rgb_451x300");
    group.bench_function("oxipix", |b| {
        b.iter(|| median::median_blur(black_box(&rgb), 2))
    });
    group.bench_function("imageproc", |b| {
        b.iter(|| median_filter(black_box(&rgb), 2, 2))
    });
    group.finish();

    let mask = Mask::square(2);
    let mut group = c.benchmark_group("erode_dilate_5x5_303x384");
    group.bench_function("oxipix_erode", |b| {
        b.iter(|| morph::erode(black_box(&coins), 2, 2))
    });
    group.bench_function("imageproc_erode", |b| {
        b.iter(|| grayscale_erode(black_box(&coins), &mask))
    });
    group.bench_function("oxipix_dilate", |b| {
        b.iter(|| morph::dilate(black_box(&coins), 2, 2))
    });
    group.bench_function("imageproc_dilate", |b| {
        b.iter(|| grayscale_dilate(black_box(&coins), &mask))
    });
    group.finish();

    let mut group = c.benchmark_group("open_close_7x7_303x384");
    let mask = Mask::square(3);
    group.bench_function("oxipix_open", |b| {
        b.iter(|| morph::open(black_box(&coins), 3, 3))
    });
    group.bench_function("imageproc_open", |b| {
        b.iter(|| grayscale_open(black_box(&coins), &mask))
    });
    group.bench_function("oxipix_close", |b| {
        b.iter(|| morph::close(black_box(&coins), 3, 3))
    });
    group.bench_function("imageproc_close", |b| {
        b.iter(|| grayscale_close(black_box(&coins), &mask))
    });
    group.finish();
    wave_two(c, &rgb, &photo);
}
/// Wave 2: blur, pyrDown, derivatives, Canny, bilateral and filter2D.
fn wave_two(c: &mut Criterion, rgb: &RgbImage, grey: &GrayImage) {
    let mut group = c.benchmark_group("smoothing_rgb_451x300");
    group.bench_function("oxipix_gaussian", |b| {
        b.iter(|| blur::gaussian_blur(black_box(rgb), 1.1))
    });
    group.bench_function("imageproc_gaussian", |b| {
        b.iter(|| gaussian_blur_f32(black_box(rgb), 1.1))
    });
    let taps = [0.2f32; 5];
    group.bench_function("oxipix_box", |b| {
        b.iter(|| blur::box_blur(black_box(rgb), 2))
    });
    group.bench_function("imageproc_box", |b| {
        b.iter(|| separable_filter_equal(black_box(rgb), &taps))
    });
    let binomial = [
        1.0f32 / 16.0,
        4.0 / 16.0,
        6.0 / 16.0,
        4.0 / 16.0,
        1.0 / 16.0,
    ];
    group.bench_function("oxipix_pyr_down", |b| {
        b.iter(|| pyramid::pyr_down(black_box(rgb)))
    });
    group.bench_function("imageproc_pyr_down", |b| {
        b.iter(|| {
            let blurred = separable_filter_equal(black_box(rgb), &binomial);
            RgbImage::from_fn(rgb.width().div_ceil(2), rgb.height().div_ceil(2), |x, y| {
                *blurred.get_pixel(2 * x, 2 * y)
            })
        })
    });
    group.bench_function("oxipix_pyr_up", |b| {
        b.iter(|| pyramid::pyr_up(black_box(rgb)))
    });
    group.finish();

    let mut group = c.benchmark_group("derivatives_gray_451x300");
    group.bench_function("oxipix_sobel_x", |b| {
        b.iter(|| gradient::sobel_x(black_box(grey)))
    });
    group.bench_function("imageproc_sobel_x", |b| {
        b.iter(|| horizontal_sobel(black_box(grey)))
    });
    group.bench_function("oxipix_laplacian", |b| {
        b.iter(|| gradient::laplacian(black_box(grey)))
    });
    group.bench_function("imageproc_laplacian", |b| {
        b.iter(|| laplacian_filter(black_box(grey)))
    });
    group.bench_function("oxipix_canny", |b| {
        b.iter(|| canny::canny(black_box(grey), 50.0, 150.0))
    });
    group.bench_function("imageproc_canny", |b| {
        b.iter(|| ip_canny(black_box(grey), 50.0, 150.0))
    });
    let box5 = Kernel::new(&[1.0f32 / 25.0; 25], 5, 5);
    let kernel = [1.0f32 / 25.0; 25];
    group.bench_function("oxipix_filter2d_5x5", |b| {
        b.iter(|| filter2d::filter2d(black_box(grey), &kernel, 5))
    });
    group.bench_function("imageproc_filter2d_5x5", |b| {
        b.iter(|| {
            ip_filter::<image::Luma<u8>, _, _, image::Luma<u8>>(black_box(grey), box5, |v| v as u8)
        })
    });
    group.finish();

    // imageproc 0.25 reads `window_size` differently from 0.27, so there is no like-for-like comparison here;
    // the guide's `comparisons/opencv` harness compares bilateral filters with imageproc 0.27 and OpenCV.
    c.bench_function("bilateral_rgb_451x300_oxipix", |b| {
        b.iter(|| bilateral::bilateral_filter(black_box(rgb), 2, 30.0, 2.0))
    });
}

/// CLAHE at 256x256, 1080p and A4@300dpi with OpenCV's default 8x8 grid; `equalize_hist` is the global baseline.
fn clahe_bench(c: &mut Criterion) {
    for (name, w, h) in [
        ("256", 256, 256),
        ("1080p", 1920, 1080),
        ("a4_300dpi", 2480, 3508),
    ] {
        let img = noise(w, h, 4);
        let mut group = c.benchmark_group(format!("clahe_{name}"));
        group.bench_function("oxipix_clahe_8x8_clip2", |b| {
            b.iter(|| clahe::clahe(black_box(&img), 2.0, (8, 8)))
        });
        group.bench_function("oxipix_equalize_hist", |b| {
            b.iter(|| equalize::equalize_hist(black_box(&img)))
        });
        group.finish();
    }
}

/// A page-like binary picture: a grid of filled blobs, some with holes, so borders are long and nested.
fn blobs(w: u32, h: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        let (cx, cy) = (x % 40, y % 40);
        let inside = (3..33).contains(&cx) && (3..33).contains(&cy);
        let hole = (14..22).contains(&cx) && (14..22).contains(&cy) && (x / 40 + y / 40) % 2 == 0;
        Luma([if inside && !hole { 255 } else { 0 }])
    })
}

/// Contours at a small (256x256), a medium (1080p) and a large (A4 page at 300 dpi) picture.
fn contours_bench(c: &mut Criterion) {
    for (name, w, h) in [
        ("256", 256, 256),
        ("1080p", 1920, 1080),
        ("a4_300dpi", 2480, 3508),
    ] {
        let img = blobs(w, h);
        let mut group = c.benchmark_group(format!("find_contours_{name}"));
        group.bench_function("oxipix_tree", |b| {
            b.iter(|| contours::find_contours(black_box(&img), contours::Retrieval::Tree))
        });
        group.bench_function("oxipix_external", |b| {
            b.iter(|| contours::find_contours(black_box(&img), contours::Retrieval::External))
        });
        group.bench_function("imageproc", |b| {
            b.iter(|| imageproc::contours::find_contours::<i32>(black_box(&img)))
        });
        group.finish();
    }
}

/// Sharpening at 256x256, 1080p and A4@300dpi, as `GaussianBlur + addWeighted` and `filter2D` do it in OpenCV.
fn sharpen_bench(c: &mut Criterion) {
    for (name, w, h) in [
        ("256", 256, 256),
        ("1080p", 1920, 1080),
        ("a4_300dpi", 2480, 3508),
    ] {
        let img = noise(w, h, 5);
        let mut group = c.benchmark_group(format!("sharpen_{name}"));
        group.bench_function("oxipix_unsharp_sigma1.5_amount1", |b| {
            b.iter(|| sharpen::unsharp_mask(black_box(&img), 1.5, 1.0, 0))
        });
        group.bench_function("oxipix_laplacian_sharpen", |b| {
            b.iter(|| sharpen::laplacian_sharpen(black_box(&img), 1.0))
        });
        group.finish();
    }
}

criterion_group!(
    benches,
    bench,
    resize_bench,
    clahe_bench,
    contours_bench,
    sharpen_bench,
    components_bench,
    thin_bench,
    hash_bench,
    undistort_bench,
    features_bench
);
criterion_main!(benches);

use imageproc::region_labelling::{Connectivity as RefConnectivity, connected_components};
use oxipix::imgproc::components::{Connectivity, connected_components_with_stats};

/// Small, medium and large pictures: 256x256, 1080p and an A4 page at 300 dpi.
const SIZES: [(&str, u32, u32); 3] = [
    ("small", 256, 256),
    ("medium_1080p", 1920, 1080),
    ("large_a4_300dpi", 2480, 3508),
];

/// Random speckle at about 45 % density: the worst case, with a run every few pixels.
fn component_speckle(w: u32, h: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        let hash = (x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ 7)
            .wrapping_mul(0xC2B2_AE3D);
        Luma([if (hash >> 24) as u8 > 140 { 255 } else { 0 }])
    })
}

/// `connected_components_with_stats` against `imageproc` (labels only) at three sizes; the OpenCV timings of
/// the same pictures come from `cv::connectedComponentsWithStats`, see the pull request.
fn components_bench(c: &mut Criterion) {
    for (picture, make) in [
        ("blobs", blobs as fn(u32, u32) -> GrayImage),
        ("speckle", component_speckle),
    ] {
        for (size, w, h) in SIZES {
            let img = make(w, h);
            let mut group = c.benchmark_group(format!("components_{picture}_{size}"));
            group.bench_function("oxipix_eight", |b| {
                b.iter(|| connected_components_with_stats(black_box(&img), Connectivity::Eight))
            });
            group.bench_function("oxipix_four", |b| {
                b.iter(|| connected_components_with_stats(black_box(&img), Connectivity::Four))
            });
            group.bench_function("imageproc_eight", |b| {
                b.iter(|| connected_components(black_box(&img), RefConnectivity::Eight, Luma([0])))
            });
            group.finish();
        }
    }
}

use oxipix::imgproc::thin::{ThinOptions, thin_regions};

/// `thin_regions` on the 4,000 x 4,000 picture of its acceptance criteria; `imageproc` and OpenCV have no such function.
fn thin_bench(c: &mut Criterion) {
    let img = blobs(4000, 4000);
    c.bench_function("thin_regions_4000x4000", |b| {
        b.iter(|| thin_regions(black_box(&img), 12.0, &ThinOptions::default()))
    });
}

use oxipix::imgproc::hash::{dhash, phash};

/// `phash` and `dhash` at a small, a medium and a large picture (256x256, 1080p, A4 at 300 dpi). `imageproc`
/// has no perceptual hash; the OpenCV and `oximedia-cv` timings come from the pull request.
fn hash_bench(c: &mut Criterion) {
    for (size, w, h) in [
        ("small", 256, 256),
        ("medium_1080p", 1920, 1080),
        ("large_a4_300dpi", 2480, 3508),
    ] {
        let img = noise(w, h, 3);
        let mut group = c.benchmark_group(format!("hash_{size}"));
        group.bench_function("phash", |b| b.iter(|| phash(black_box(&img))));
        group.bench_function("dhash", |b| b.iter(|| dhash(black_box(&img))));
        group.finish();
    }
}

use oxipix::imgproc::undistort::{Distortion, Intrinsics, undistort};

/// `undistort` on grey and RGBA pictures at a small, a medium and a large size (256x256, 1080p, A4 at 300
/// dpi) with docula's camera: 65 degrees of field of view and `k1 = 0.15`. `imageproc` has no lens
/// correction; the OpenCV timings (`cv::undistort`) come from the pull request.
fn undistort_bench(c: &mut Criterion) {
    for (size, w, h) in [
        ("small", 256, 256),
        ("medium_1080p", 1920, 1080),
        ("large_a4_300dpi", 2480, 3508),
    ] {
        let grey = GrayImage::from_fn(w, h, |x, y| Luma([(40 + x * 150 / w + y * 60 / h) as u8]));
        let rgba = image::RgbaImage::from_fn(w, h, |x, y| {
            image::Rgba([
                grey.get_pixel(x, y).0[0],
                (x * 255 / w) as u8,
                (y * 255 / h) as u8,
                255,
            ])
        });
        let k = Intrinsics::from_fov(w, h, 65.0_f32.to_radians());
        let d = Distortion::barrel(0.15);
        let mut group = c.benchmark_group(format!("undistort_{size}"));
        group.bench_function("oxipix_gray", |b| {
            b.iter(|| undistort(black_box(&grey), &k, &d))
        });
        group.bench_function("oxipix_rgba", |b| {
            b.iter(|| undistort(black_box(&rgba), &k, &d))
        });
        group.finish();
    }
}

use oxipix::imgproc::resize::{ResizeCompat, resize};

/// `resize` with `INTER_LINEAR` at the sizes of the adoption gate (256x256, 1080p, 4K), shrinking by 1.2 (the
/// ORB pyramid step) and enlarging by 2, grey and RGB, in both compatibility modes against `image`'s triangle
/// filter. The OpenCV timings come from the guide's `comparisons/opencv` harness.
fn resize_bench(c: &mut Criterion) {
    for (size, w, h) in [
        ("small", 256, 256),
        ("medium_1080p", 1920, 1080),
        ("large_4k", 3840, 2160),
    ] {
        let grey = GrayImage::from_fn(w, h, |x, y| Luma([(x * 7 + y * 13 + (x ^ y)) as u8]));
        let rgb = RgbImage::from_fn(w, h, |x, y| {
            Rgb([grey.get_pixel(x, y).0[0], (x % 251) as u8, (y % 241) as u8])
        });
        for (name, num, den) in [("down_1_2", 5, 6), ("up_2", 2, 1)] {
            let (dw, dh) = (w * num / den, h * num / den);
            let mut group = c.benchmark_group(format!("resize_{name}_{size}"));
            group.bench_function("oxipix_gray_kleidicv", |b| {
                b.iter(|| resize(black_box(&grey), dw, dh, ResizeCompat::KleidiCv))
            });
            group.bench_function("oxipix_gray_portable", |b| {
                b.iter(|| resize(black_box(&grey), dw, dh, ResizeCompat::Portable))
            });
            group.bench_function("oxipix_rgb_kleidicv", |b| {
                b.iter(|| resize(black_box(&rgb), dw, dh, ResizeCompat::KleidiCv))
            });
            group.bench_function("oxipix_rgb_portable", |b| {
                b.iter(|| resize(black_box(&rgb), dw, dh, ResizeCompat::Portable))
            });
            group.bench_function("image_gray_triangle", |b| {
                b.iter(|| {
                    image::imageops::resize(
                        black_box(&grey),
                        dw,
                        dh,
                        image::imageops::FilterType::Triangle,
                    )
                })
            });
            group.finish();
        }
    }
}

/// `fast` (threshold 20) with and without non-max suppression and `brief` at 500 points; the OpenCV timings
/// (`cv::FAST`) come from the pull request.
fn features_bench(c: &mut Criterion) {
    let pairs: Vec<Pair> = (0..256u32)
        .map(|i| (i % 31, i * 7 % 31, i * 11 % 31, i * 13 % 31))
        .collect();
    for (size, w, h) in SIZES {
        let img = noise(w, h, 3);
        let points: Vec<(u32, u32)> = (0..500)
            .map(|i| (20 + i * 97 % (w - 40), 20 + i * 61 % (h - 40)))
            .collect();
        let mut group = c.benchmark_group(format!("features_{size}"));
        group.bench_function("fast_nms", |b| b.iter(|| fast(black_box(&img), 20, true)));
        group.bench_function("fast_all", |b| b.iter(|| fast(black_box(&img), 20, false)));
        group.bench_function("brief_500", |b| {
            b.iter(|| brief(black_box(&img), &points, &pairs))
        });
        group.finish();
    }
}
