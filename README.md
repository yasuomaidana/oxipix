# oxipix

[![crates.io](https://img.shields.io/crates/v/oxipix.svg)](https://crates.io/crates/oxipix)
[![docs.rs](https://docs.rs/oxipix/badge.svg)](https://docs.rs/oxipix)
[![CI](https://github.com/yasuomaidana/oxipix/actions/workflows/ci.yml/badge.svg)](https://github.com/yasuomaidana/oxipix/actions/workflows/ci.yml)
[![MSRV](https://img.shields.io/badge/rustc-1.89%2B-blue.svg)](https://blog.rust-lang.org/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Pure-Rust OpenCV-style image processing kernels on [`image`](https://crates.io/crates/image) buffers.**

oxipix aims to replace the OpenCV functions people actually use (filtering, morphology, edges and contours, warps,
features, template matching and more) without a native toolchain: no system OpenCV, no libclang, no C++ compiler.
Optional wgpu acceleration, mosaic stitching and raster-to-vector tracing sit beside the kernels. Capturing documents
from phone photographs is one use of them, not the scope of the project.

**Where it stands:** parity with OpenCV is a goal that has **not been reached**. oxipix covers a part of OpenCV, not
all of it (no codecs, video I/O, GUI, camera calibration or DNN), and OpenCV is faster on most measured operations:
see [Performance](#performance-against-opencv). The plans that set the scope and the speed bar,
[ADR-0005](https://github.com/yasuomaidana/oxipix/blob/main/docs/adr/0005-opencv-parity-scope.md) and
[ADR-0006](https://github.com/yasuomaidana/oxipix/blob/main/docs/adr/0006-adoption-gate.md), are still **Proposed**.

> **Released versus `main`:** crates.io has only **0.1.0**. It contains `mosaic`, `vectorize` and `gpu` in a single
> crate. It has **no `imgproc`, no `parallel` and no sub-crates**. Everything else described here is on `main` until the
> next release.

## Crates

All of them live in this repository. Only `oxipix` is on crates.io today.

| Crate | In the facade as | Default | Contents |
|---|---|---|---|
| [`oxipix`](https://github.com/yasuomaidana/oxipix) | - | - | facade that re-exports the crates below |
| [`oxipix-imgproc`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-imgproc) | `oxipix::imgproc` | yes | the OpenCV-style kernels |
| [`oxipix-gpu`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-gpu) | `oxipix::gpu` | no | wgpu convolution, warp and undistortion with CPU fallback |
| [`oxipix-mosaic`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-mosaic) | `oxipix::mosaic` | yes | registration, unwarping, stitching |
| [`oxipix-vectorize`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-vectorize) | `oxipix::vectorize` | yes | tracing to SVG |
| [`oxipix-core`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-core) | - | - | shared luminance and row bands |

## What exists

Paths are under `oxipix::`. "OpenCV" names the closest counterpart; a name there does not promise identical borders,
rounding, parameters or types. A dash means there is no direct counterpart. Image kernels work on 8-bit `image` buffers.

### Filters (`imgproc`)

| oxipix | OpenCV |
|---|---|
| `blur::box_blur` | `cv::blur` |
| `blur::{gaussian_blur, gaussian_blur_radius}` | `cv::GaussianBlur` |
| `median::median_blur` | `cv::medianBlur` |
| `bilateral::bilateral_filter` | `cv::bilateralFilter` |
| `filter2d::filter2d` (square, odd side) | `cv::filter2D` |
| `gradient::{sobel_x, sobel_y}` (3x3, `i16` output) | `cv::Sobel` |
| `gradient::laplacian` | `cv::Laplacian` (`ksize = 1`) |
| `gradient::scale_abs` | `cv::convertScaleAbs` |
| `gradient::normalize_abs` | - |
| `pyramid::pyr_down` | `cv::pyrDown` |
| `pyramid::pyr_up` | `cv::pyrUp` |
| `sharpen::{unsharp_mask, laplacian_sharpen}` | - |

On `pyramid::pyr_up`, the explicit SIMD kernel is AVX2 (x86_64) only. There is no NEON kernel: aarch64 runs the
autovectorised scalar code, so any speed claim for `pyr_up` holds for AVX2 only.

### Morphology (`imgproc::morph`, greyscale, rectangular window)

| oxipix | OpenCV |
|---|---|
| `erode`, `dilate` | `cv::erode`, `cv::dilate` |
| `open`, `close`, `top_hat`, `black_hat`, `gradient` | `cv::morphologyEx` |

### Detection (`imgproc`)

| oxipix | OpenCV |
|---|---|
| `canny::canny` (includes a Gaussian blur, sigma 1.4) | `cv::GaussianBlur` + `cv::Canny` |
| `canny::canny_from_gradients` | `cv::Canny` (derivative input) |
| `contours::find_contours` | `cv::findContours` |
| `contours::approx_poly_dp` | `cv::approxPolyDP` |
| `contours::contour_area`, `contours::bounding_rect` | `cv::contourArea`, `cv::boundingRect` |
| `components::connected_components_with_stats` | `cv::connectedComponentsWithStats` |
| `template::match_template` (SSE, cross-correlation, both also normalised) | `cv::matchTemplate` |

### Colour, arithmetic and thresholds (`imgproc`)

| oxipix | OpenCV |
|---|---|
| `arith::add_weighted` | `cv::addWeighted` |
| `arith::convert_scale` | `cv::Mat::convertTo` |
| `threshold::histogram` | `cv::calcHist` |
| `threshold::{otsu_level, threshold_binary}` | `cv::threshold` (`THRESH_OTSU`, `THRESH_BINARY`) |
| `threshold::rgb_to_hsv_full` | `cv::cvtColor` (`HSV_FULL`, one pixel) |
| `threshold::in_range_hsv` | `cv::cvtColor` + `cv::inRange` |
| `equalize::equalize_hist` | `cv::equalizeHist` |
| `clahe::clahe` | `cv::CLAHE` |
| `hash::phash` | `cv::img_hash::PHash` |
| `hash::{dhash, hamming_distance}` | - |

### Geometry (`imgproc`)

| oxipix | OpenCV |
|---|---|
| `warp::{warp_affine, warp_affine_into}` (destination-to-source map, bilinear) | `cv::warpAffine` with `WARP_INVERSE_MAP` |
| `warp::{warp_perspective, warp_perspective_into}` | `cv::warpPerspective` with `WARP_INVERSE_MAP` |
| `warp::{remap, remap_into}` (bilinear, black border) | `cv::remap` |
| `warp::invert_affine` | `cv::invertAffineTransform` |
| `warp::homography` (four point pairs) | `cv::getPerspectiveTransform` |
| `warp::solve8` (8x8 linear system) | - |
| `resize::{resize, resize_into}` (u8, 1 to 4 channels; `INTER_LINEAR` with `ResizeCompat::Portable` or `KleidiCv`, `INTER_LINEAR_EXACT` with `Exact`; byte-exact) | `cv::resize` |
| `undistort::undistort`, with `Intrinsics` and `Distortion` | `cv::undistort` |
| `distance::{euclidean, city_block, chessboard}` | `cv::distanceTransform` |
| `phase::phase_correlate` | `cv::phaseCorrelate` |

### Features (`imgproc::features`)

| oxipix | OpenCV |
|---|---|
| `fast` (`fast9` + `suppress_non_max` in one pass) | `cv::FAST` (`TYPE_9_16`, same corners, scores and order) |
| `strongest` | `cv::KeyPointsFilter::retainBest` |
| `brief` (you supply the test pattern) | `BriefDescriptorExtractor` (contrib) |
| `hamming`, `match_nearest` | `cv::BFMatcher` with `NORM_HAMMING` |

### ORB (`imgproc::orb`)

| oxipix | OpenCV |
|---|---|
| `orb_detect`, `orb_compute`, `orb_detect_and_compute` (and `_masked`) with `OrbParams` | `cv::ORB` (`WTA_K` 2) |

Keypoints and descriptors equal OpenCV 5.1.0 bit for bit, in its order, on macOS (Apple silicon) and on Linux with
glibc (x86_64, arm64), each against OpenCV built on that platform. The platforms differ from each other because
OpenCV does. Other targets are not checked. With default parameters `orb_detect_and_compute` takes 0.3 to 1.05 times as long as `cv::ORB` on macOS arm64 and
Linux x86_64 and arm64, at 256x256, 1080p and 4K
([measurements](https://github.com/yasuomaidana/oxipix/blob/main/docs/research/opencv-parity/results/gate/orb.md)).

### Hough (`imgproc::hough`)

| oxipix | OpenCV |
|---|---|
| `hough_lines` (1 px and 1 degree resolution) | `cv::HoughLines` |
| `hough_circles` | `cv::HoughCircles` (`HOUGH_GRADIENT`) |

### Quality metrics (`imgproc::quality`, greyscale)

| oxipix | OpenCV |
|---|---|
| `mse`, `psnr` | `cv::PSNR` (identical images give 100 in oxipix) |
| `ssim` | `cv::quality::QualitySSIM` (contrib) |

### GPU (`gpu`, feature `gpu`, RGBA8 only)

| oxipix | What it does |
|---|---|
| `GpuImageExt::{gpu_filter3x3, gpu_blur3x3, gpu_laplacian_sharpen}` | 3x3 convolution |
| `GpuImageExt::gpu_warp_perspective` | bilinear perspective warp, white outside the source |
| `GpuImageExt::gpu_undistort` (with `imgproc`) | lens undistortion |
| `GpuContext::{global, new, adapter_name, convolve3x3, warp_perspective, undistort}`, `GpuError` | direct access |
| `GpuContext::chain`, `GpuChain::{then, run, run_keep_all}` on a resident `GpuImage` | several operations in one submission |
| `GpuOp`, `Convolve3x3`, `WarpPerspective`, `Undistort` (with `imgproc`) | the chainable operations and their CPU twins |
| `cpu::{convolve3x3, warp_perspective}` | single-threaded CPU reference and fallback |
| `shaders` | the WGSL sources |

wgpu runs on Metal, Vulkan or DX12; these are not OpenCV's CUDA or OpenCL modules.

### Mosaic (`mosaic`)

| oxipix | What it does |
|---|---|
| `unwarp_quad_rgba` | straighten a quadrilateral into a rectangle |
| `auto_dewarp_dominant_quad` | crop to the bounding box of the dominant page |
| `detect_strip_overlap_zmad`, `estimate_orthogonal_drift_ecc`, `OverlapAxis` | strip registration |
| `stitch_pair_vertical`, `stitch_pair_horizontal`, `stitch_frames_feathered` | stitching at known offsets |
| `stitch_panorama` | feature-based panorama (roughly the job of `cv::Stitcher`, much simpler) |
| `rgb_to_luma_u8`, `rgba_to_luma_vec`, `map_rgb_channels`, `map_rgba_channels`, `MosaicError` | helpers |

### Vectorize (`vectorize`)

| oxipix | What it does |
|---|---|
| `vectorize_rgba_to_svg`, `VectorizeConfig` | raster to SVG |
| `otsu_threshold`, `trace_moore_neighbor_contours` | binarise and trace |
| `simplify_rdp`, `perpendicular_distance` | Ramer-Douglas-Peucker simplification |
| `VectorizedGraphic`, `SvgVectorPath` | result types and SVG output |

## Install

```toml
[dependencies]
oxipix = "0.2"
image = { version = "0.25", features = ["png", "jpeg"] }
```

oxipix depends on `image` with default features off, so enable the codecs you need on your own dependency.
Requires Rust 1.89 or newer.

### Features

| Feature | Default | Effect | In 0.1.0 |
|---|---|---|---|
| `imgproc` | yes | the kernels | no |
| `mosaic` | yes | registration and stitching (enables `imgproc`) | yes, without `imgproc` |
| `vectorize` | yes | tracing to SVG | yes |
| `gpu` | no | wgpu acceleration | yes, filter and warp only |
| `parallel` | no | threaded kernels (enables `imgproc`) | no |
| `apple-pool` | yes | on Apple targets, a spinning-then-parking worker pool for `parallel` (enables `imgproc`); no effect elsewhere | no |

With `parallel`, these split large outputs (262,144 elements and up) into row bands on the rayon pool: box and
Gaussian blur, median, bilateral, `filter2d`, `pyr_down`, `pyr_up`, sharpening, CLAHE, the warps, `remap`,
`undistort`, the FFTs behind `match_template` and `phase_correlate`, and `stitch_frames_feathered`; functions built on
them benefit in those stages. Results are the same with and without it. Choose the thread count with
`rayon::ThreadPoolBuilder::new().num_threads(n).build()?.install(|| ..)`.

On Apple targets `parallel` runs the small, fast kernels on a dedicated spin-then-park pool instead of rayon. That pool is
the only place with `unsafe` and `Box::leak` in the band code (contained as ADR-0006 requires). Disable it with
`default-features = false` (re-enable `mosaic`, `vectorize` and `imgproc` as needed) and the bands take the portable
rayon path; the pool code is then not compiled.

## Quickstart

Kernels (`main` only): blur, find edges, and list the outlines of a mask.

```rust
use image::{GrayImage, Luma};
use oxipix::imgproc::{blur, canny, contours, morph, threshold};

let picture = GrayImage::from_fn(64, 64, |x, y| {
    Luma([if (16..48).contains(&x) && (16..48).contains(&y) { 220 } else { 20 }])
});

let smooth = blur::gaussian_blur(&picture, 1.1);
let edges = canny::canny(&picture, 50.0, 150.0);
let mask = threshold::threshold_binary(&smooth, threshold::otsu_level(&smooth));
let cleaned = morph::open(&mask, 1, 1);
let outlines = contours::find_contours(&cleaned, contours::Retrieval::External);

assert_eq!(edges.dimensions(), picture.dimensions());
assert_eq!(outlines.len(), 1);
```

Straighten a tilted receipt:

```rust
use image::{Rgba, RgbaImage};
use oxipix::mosaic::unwarp_quad_rgba;

fn main() -> Result<(), oxipix::mosaic::MosaicError> {
    let photo = RgbaImage::from_fn(400, 300, |x, y| Rgba([(x / 2) as u8, (y / 2) as u8, 128, 255]));

    // Corners in the photo: top-left, top-right, bottom-right, bottom-left.
    let corners = [(40.0, 30.0), (360.0, 50.0), (340.0, 270.0), (20.0, 240.0)];
    let page = unwarp_quad_rgba(&photo, &corners, 320, 240)?;

    assert_eq!(page.dimensions(), (320, 240));
    Ok(())
}
```

Trace a shape into SVG:

```rust
use image::{Rgba, RgbaImage};
use oxipix::vectorize::{VectorizeConfig, vectorize_rgba_to_svg};

let scan = RgbaImage::from_fn(64, 64, |x, y| {
    if (16..48).contains(&x) && (16..48).contains(&y) {
        Rgba([0, 0, 0, 255])
    } else {
        Rgba([255, 255, 255, 255])
    }
});

let graphic = vectorize_rgba_to_svg(&scan, VectorizeConfig { grid_step: 1.0, rdp_epsilon: 1.5 });
assert_eq!(graphic.paths.len(), 1);
println!("{}", graphic.to_svg_string());
```

Blur on the GPU (feature `gpu`; the same call runs on the CPU when there is no adapter):

```rust
# #[cfg(feature = "gpu")]
# {
use oxipix::gpu::GpuImageExt;

let page = image::RgbaImage::new(64, 64);
let blurred = page.gpu_blur3x3();
assert_eq!(blurred.dimensions(), (64, 64));
# }
```

Runnable programs are in [`examples/`](https://github.com/yasuomaidana/oxipix/tree/main/examples): `unwarp_receipt`, `vectorize_svg`,
`gpu_blur` (`--features gpu`), `gpu_vs_threads` and `gpu_chain` (`--features gpu,parallel`).

## Performance against OpenCV

> **Indicative numbers, not release-gate results.** Measured 2026-12-15 on one Apple M3 (8 threads, macOS,
> aarch64) against OpenCV 5.1.0 (Homebrew build with the KleidiCV 26.09 and carotene HALs, TBB). The load average was
> 6 at the start of the run and 10.6 at the end. Nothing here is measured on x86_64.

**Short version: OpenCV is still faster on most of what was measured.** Of 26 rows with comparable timings (the
ORB row is excluded, `find_contours` was not measured), oxipix is within 1.05x of OpenCV or faster on **12 on one
thread** and **9 on all threads**; it is slower on 14 and 17. In the size sweep it is within 1.05x or faster in 8 of 24
cells on one thread and 4 of 24 on all threads. Some of these rows are `not checked`. The largest gaps are the median
filter (7x to 14x on one or all threads, 33x on the small photograph with all threads), the distance transform
(4x), erosion (3.6x), bilateral filtering (3.7x on one thread) and, on all threads, the unthreaded `convert_scale` (5.7x).
`pyr_down`, FAST and FAST + BRIEF + matching, the slowest rows of the 2026-12-05 table, are now at or ahead of OpenCV
on one thread.

Times are median wall-clock milliseconds, without image decoding. `ratio` is oxipix time divided by OpenCV time:
below 1 oxipix is faster, above 1 it is slower. **One thread** is oxipix in a one-thread rayon pool against
`cv::setNumThreads(1)`, both allocating a fresh output on every call. **All threads** is oxipix with `parallel` on the
default rayon pool against OpenCV's default 8 threads; there OpenCV reuses its output buffer and oxipix allocates one.
Kernels without a threaded path, and outputs under 262,144 elements, run on one thread in both columns. The measured
oxipix source is commit `3834b7c` (0.2.1, without the optional fat-LTO build).

**Output check** compares only the output size and mean value (within 2 grey levels or 5 %), or the element count
(within 25 %; 35 % for matches). `match` is therefore not pixel-for-pixel parity. `not checked` means the harness has
no fingerprint for that result (a float map, a list, a number, or an `Option` wrapper), so equal work is not confirmed.

### Tutorial-sized inputs (ms)

| Operation (oxipix / OpenCV) | Input | 1 thread: oxipix | OpenCV | ratio | All threads: oxipix | OpenCV | ratio | Output check |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `arith::add_weighted` / `addWeighted` | 320x240 RGB | 0.064 | 0.038 | 1.68 | 0.064 | 0.022 | 2.91 | not checked (a) |
| `arith::convert_scale` / `convertTo` | 600x400 RGB | 0.137 | 0.064 | 2.14 | 0.137 | 0.024 | 5.71 | match |
| `quality::psnr` / PSNR | 868x600 grey | 0.018 | 0.147 | 0.12 | 0.019 | 0.094 | 0.20 | not checked (a, b) |
| `quality::ssim` / SSIM, 11x11 | 868x600 grey | 5.628 | 3.109 | 1.81 | 5.638 | 3.204 | 1.76 | not checked (a, b) |
| `features::fast` / `FAST` | 868x600 grey | 0.282 | 0.576 | 0.49 | 0.225 | 0.565 | 0.40 | match (c); indicative, measured under load |
| `orb::orb_detect_and_compute` / `ORB` | 868x600 grey | 3.835 | 5.690 | 0.67 | 3.498 | 6.132 | 0.57 | match (d); indicative, measured at a load of 28 |
| FAST + BRIEF + matching / same | 868x600 vs 856x593 grey | 2.050 | 2.455 | 0.84 | 1.539 | 2.340 | 0.66 | match (e) |
| `warp::warp_perspective` / `warpPerspective` | 640x480 RGB | 0.906 | 0.602 | 1.50 | 0.283 | 0.134 | 2.11 | match |
| `otsu_level` + `threshold_binary` / `THRESH_OTSU` | 384x303 grey | 0.036 | 0.032 | 1.12 | 0.037 | 0.032 | 1.16 | match |
| `threshold::in_range_hsv` / `cvtColor` + `inRange` | 320x240 RGB | 0.261 | 0.125 | 2.09 | 0.262 | 0.125 | 2.10 | match |
| `equalize::equalize_hist` / `equalizeHist` | 868x600 grey | 0.322 | 0.270 | 1.19 | 0.325 | 0.657 | 0.49 | match |
| `morph::erode` 5x5 / `erode` | 384x303 grey | 0.036 | 0.010 | 3.60 | 0.037 | 0.010 | 3.70 | match |
| `morph::top_hat` 7x7 / `morphologyEx` | 384x303 grey | 0.067 | 0.029 | 2.31 | 0.067 | 0.029 | 2.31 | match |
| `distance::euclidean` / `distanceTransform` | 384x303 mask | 1.008 | 0.248 | 4.06 | 0.975 | 0.247 | 3.95 | not checked (a, f) |
| `contours::find_contours` / `findContours` | 560x420 mask | not measured | 0.158 | - | not measured | 0.132 | - | - |
| `blur::box_blur` 5x5 / `blur` | 451x300 RGB | 0.232 | 0.239 | 0.97 | 0.115 | 0.240 | 0.48 | match |
| `blur::gaussian_blur` 1.1 / `GaussianBlur` | 451x300 RGB | 0.273 | 0.198 | 1.38 | 0.127 | 0.080 | 1.59 | match (g) |
| `median::median_blur` 5x5 / `medianBlur` | 451x300 RGB | 3.243 | 0.438 | 7.40 | 3.239 | 0.098 | 33.05 | match |
| `bilateral::bilateral_filter` d=5 / `bilateralFilter` | 451x300 RGB | 3.025 | 0.811 | 3.73 | 0.681 | 0.436 | 1.56 | match (h) |
| `filter2d::filter2d` 5x5 / `filter2D` | 451x300 RGB | 0.896 | 1.012 | 0.89 | 0.284 | 0.717 | 0.40 | match |
| Gaussian + `gradient::laplacian` / `Laplacian` | 868x600 grey | 0.749 | 0.743 | 1.01 | 0.646 | 0.477 | 1.35 | match (i) |
| `gradient::sobel_x` + `scale_abs` / `Sobel` | 868x600 grey | 0.097 | 0.142 | 0.68 | 0.098 | 0.142 | 0.69 | match |
| `canny::canny` / `GaussianBlur` + `Canny` | 868x600 grey | 1.809 | 2.288 | 0.79 | 1.752 | 0.679 | 2.58 | match |
| Canny + `hough::hough_lines` / `HoughLines` | 868x600 grey | 6.125 | 6.598 | 0.93 | 6.034 | 2.295 | 2.63 | match |
| `hough::hough_circles` / `HoughCircles` | 384x303 grey | 0.915 | 3.985 | 0.23 | 0.914 | 1.371 | 0.67 | not checked (a, j) |
| `pyramid::pyr_down` x3 / `pyrDown` | 451x300 RGB | 0.039 | 0.045 | 0.87 | 0.040 | 0.039 | 1.03 | match |
| `warp::warp_affine` / `warpAffine` | 512x512 RGB | 0.661 | 0.266 | 2.48 | 0.206 | 0.067 | 3.07 | match |
| `template::match_template` SSE / `TM_SQDIFF` | 451x300 vs 40x40 grey | 1.073 | 1.666 | 0.64 | 1.071 | 0.891 | 1.20 | not checked (a) |

Notes:

- (a) No comparable fingerprint on one or both sides.
- (b) The OpenCV side is the PSNR or SSIM formula written with OpenCV primitives, not a dedicated OpenCV function, and
  the second input is blurred by each side's own library. The PSNR figure is not stable: an optimised build of the same
  code (fat LTO, `target-cpu=native`) measured 0.160 ms instead of 0.022 ms.
- (c) The harness flags this row `mismatch` because another library it measures finds fewer corners; oxipix (2095
  corners) and OpenCV (2091) agree.
- (d) Full ORB on both sides with default parameters; the output is equal to OpenCV's keypoint for keypoint (see the ORB section). The machine was far above the ADR-0006 load limit, so these figures are indicative; the controlled gate figures, for 256x256, 1080p and 4K on three platforms, are in `docs/research/opencv-parity/results/gate/orb.md`.
- (e) Compares the number of matches that agree with the known shift; the BRIEF test patterns differ.
- (f) oxipix computes the exact Euclidean transform; OpenCV's `DIST_L2` with a 3x3 mask is an approximation.
- (g) oxipix uses a 7x7 window here (`ceil(2 sigma)` taps a side), OpenCV was given 5x5: oxipix does more work.
- (h) The spatial sigma differs: 2 for oxipix, 30 for OpenCV.
- (i) The Laplacian apertures differ: oxipix has the `ksize = 1` stencil, OpenCV was run with `ksize = 3`.
- (j) The circle thresholds do not mean exactly the same in both implementations.

### Size sweep, one thread (ms)

| Operation | 640x480: oxipix / OpenCV (ratio) | 1920x1080 | 3840x2160 |
|---|---:|---:|---:|
| Gaussian blur 1.1, RGB (g) | 0.595 / 0.442 (1.35) | 4.009 / 2.928 (1.37) | 17.091 / 11.655 (1.47) |
| Sobel x, grey | 0.059 / 0.087 (0.68) | 0.378 / 0.543 (0.70) | 2.165 / 2.289 (0.95) |
| Canny with blur, grey | 1.043 / 1.293 (0.81) | 6.075 / 6.807 (0.89) | 21.042 / 18.899 (1.11) |
| Median 5x5, RGB | 7.177 / 0.931 (7.71) | 48.261 / 5.642 (8.55) | 195.600 / 21.857 (8.95) |
| Erode 5x5, grey | 0.077 / 0.025 (3.08) | 0.462 / 0.168 (2.75) | 2.122 / 0.661 (3.21) |
| Bilateral d=5, RGB (h) | 6.827 / 1.830 (3.73) | 46.669 / 12.465 (3.74) | 189.388 / 50.175 (3.77) |
| Warp affine, RGB | 0.767 / 0.309 (2.48) | 5.148 / 2.034 (2.53) | 21.881 / 8.900 (2.46) |
| pyrDown, RGB (k) | 0.055 / 0.071 (0.77) | 0.336 / 0.473 (0.71) | 1.767 / 2.442 (0.72) |

### Size sweep, all threads (ms)

| Operation | 640x480: oxipix / OpenCV (ratio) | 1920x1080 | 3840x2160 |
|---|---:|---:|---:|
| Gaussian blur 1.1, RGB (g) | 0.247 / 0.166 (1.49) | 1.197 / 0.845 (1.42) | 3.980 / 3.017 (1.32) |
| Sobel x, grey | 0.059 / 0.087 (0.68) | 0.377 / 0.380 (0.99) | 2.116 / 1.694 (1.25) |
| Canny with blur, grey | 1.035 / 0.457 (2.26) | 5.319 / 1.741 (3.06) | 24.270 / 5.020 (4.83) |
| Median 5x5, RGB | 2.431 / 0.191 (12.73) | 14.983 / 1.109 (13.51) | 63.000 / 4.394 (14.34) |
| Erode 5x5, grey | 0.079 / 0.025 (3.16) | 0.463 / 0.167 (2.77) | 2.069 / 0.661 (3.13) |
| Bilateral d=5, RGB (h) | 1.440 / 0.667 (2.16) | 9.816 / 2.770 (3.54) | 40.698 / 11.183 (3.64) |
| Warp affine, RGB | 0.228 / 0.078 (2.92) | 1.207 / 0.548 (2.20) | 5.065 / 2.053 (2.47) |
| pyrDown, RGB (k) | 0.056 / 0.028 (2.00) | 0.110 / 0.130 (0.85) | 0.458 / 0.562 (0.81) |

The sweep scales two photographs to each size; the two sides use their own resize filters. Notes (g) and (h) apply.
(k) `pyr_down` row: ratios only, from the OXI-130 gate run (`bench/opencv-gate` harness, Apple M3, lower quartile of 9 interleaved rounds, 1080p and 4K, 3 channels, OpenCV 5.1.0; **indicative**: the machine load was 12 to 35, above the ADR-0006 limit of 10). The all-thread ratios use the work-stealing pool with 32 KB stripes. The same run gives r from 0.37 to 1.00 for 1 and 4 channels at every size (1 channel all-thread: 0.66 at 1080p, 0.68 at 4K); the rayon fallback without `apple-pool` misses at 1 channel (1.13 at 1080p). It is bit-exact with `cv::pyrDown`; the sweep row and the 451x300 row above were re-timed on 2026-12-15 at load 6 to 10.6 (`3834b7c`); the 640x480 all-thread cell (2.00, 0.056 ms against 0.028 ms) is a loss that the gate run did not cover and is not explained here.
All sweep rows pass the output check.

Operations in the inventory above that have no row here are **not measured** against OpenCV, among them
`find_contours`, `approx_poly_dp`, CLAHE, sharpening, `undistort`, `remap`, connected components, perceptual hashes,
phase correlation, dilation and the other compound morphology, and everything in `mosaic` and `vectorize`.

The harness is `comparisons/opencv` in [rust-cv-guide](https://github.com/yasuomaidana/rust-cv-guide); how to
reproduce is in [`docs/04_BENCHMARK_METHODOLOGY.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/04_BENCHMARK_METHODOLOGY.md).

### GPU against the threaded CPU kernels

Measured 2026-12-02 on an Apple M3 (Metal, unified memory) at load average 9.4 to 7.2, RGBA 3x3 filter, milliseconds
including upload and readback. It compares oxipix with itself, not with OpenCV.

| Operations in the chain | 640x480: CPU all threads / GPU | 1920x1080 | 3840x2160 |
|---|---:|---:|---:|
| 1 | 0.35 / 0.87 | 2.26 / 3.21 | 9.26 / 15.53 |
| 4 | 1.33 / 1.14 | 8.79 / 7.37 | 31.88 / 21.09 |
| 16 | 5.74 / 2.50 | 34.86 / 12.96 | 138.40 / 52.03 |

For one operation the threaded CPU kernel wins; the GPU pays off for long chains. These figures were taken with the
experimental predecessor of `GpuChain` and have not been measured again: each `GpuImageExt` call uploads and reads back on its own, and calling
the GPU once per operation never beat the threads. The warp figures of that study predate the current CPU warp kernel
and are not repeated here. Details:
[`07_GPU_CHAINS.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/research/opencv-parity/07_GPU_CHAINS.md).

## Known limitations

- Only part of OpenCV is covered, and most measured operations are slower than OpenCV (above). Nothing has passed the
  proposed adoption gate as a release result.
- Kernels take 8-bit `image` buffers (RGB channel order, no `Mat`, no region-of-interest views). Several are
  greyscale only: morphology, Canny, contours, components, Hough, CLAHE, quality metrics, phase correlation.
- Parameters are fewer than in OpenCV: morphology has rectangular windows only, `canny` fixes its blur,
  `hough_lines` fixes its resolution. Invalid arguments such as a non-positive sigma, an oversized blur
  radius or an even `filter2d` side panic.
- `parallel` is off by default.
- `gpu` takes RGBA8 only. A buffer over the device's storage binding limit, like a missing adapter, falls back to the
  single-threaded CPU reference, not to the `imgproc` kernels.
- With `gpu`, `unwarp_quad_rgba` fills pixels outside the source with white; the CPU warp leaves them transparent black.
- `estimate_orthogonal_drift_ecc` (a historical name; it uses phase correlation) compares a window of at most 512 x 128
  pixels from the middle of the overlap. It returns 0 for overlaps under 4 px, for a weak correlation peak, and for
  drifts of a quarter of the cross extent or more.
- `detect_strip_overlap_zmad` can pick the wrong overlap under a shadow gradient.
- `auto_dewarp_dominant_quad` crops to the bounding box of the largest outer contour; it does not estimate a
  perspective quad.
- The `vectorize` Moore tracer stops a contour after 1000 steps. (`imgproc::contours` is a separate implementation.)
- `vectorize::otsu_threshold` and `imgproc::threshold::otsu_level` are separate functions.
- CI tests Linux x86_64, Linux arm64 and macOS arm64. wasm32, iOS and Android builds are not checked.

## Relationship to upstream

CPU improvements to `image` and `rxing` themselves are developed as opt-in features on forks and proposed upstream; see
[`docs/FORKS.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/FORKS.md). oxipix does not replace either crate.

## Documentation

| | |
|---|---|
| [`docs/00_MASTER_SPECIFICATIONS.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/00_MASTER_SPECIFICATIONS.md) | Index of every document, with status |
| [`docs/01_ARCHITECTURE.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/01_ARCHITECTURE.md) | Design, the GPU path, behaviours to know about |
| [`docs/02_QUALITY_GATES.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/02_QUALITY_GATES.md) | Every CI gate, its limit and how to run it |
| [`docs/03_ROADMAP.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/03_ROADMAP.md) | What is done, open and planned |
| [`docs/04_BENCHMARK_METHODOLOGY.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/04_BENCHMARK_METHODOLOGY.md) | How numbers are measured |
| [`docs/adr/`](https://github.com/yasuomaidana/oxipix/tree/main/docs/adr) | Architecture decision records |
| [`CHANGELOG.md`](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md) | Release notes |

## Quality

Every change must pass: rustfmt, clippy with `-D warnings`, 100% line coverage, zero duplicated code, cyclomatic
complexity at most 10 and cognitive complexity at most 15 per function, at most 500 lines per file, a feature matrix,
the MSRV, rustdoc without warnings, and `cargo deny`. Behaviour of the public `mosaic` and `vectorize` functions is
pinned by golden-output tests. See [`CONTRIBUTING.md`](https://github.com/yasuomaidana/oxipix/blob/main/CONTRIBUTING.md) and
[`docs/02_QUALITY_GATES.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/02_QUALITY_GATES.md).

## License

Licensed under either of [Apache License, Version 2.0](https://github.com/yasuomaidana/oxipix/blob/main/LICENSE-APACHE) or [MIT license](https://github.com/yasuomaidana/oxipix/blob/main/LICENSE-MIT) at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in the work by you, as
defined in the Apache-2.0 license, shall be dual licensed as above, without any additional terms or conditions.

### Third-party data

The ORB sampling pattern and the sample pictures of the ORB tests come from OpenCV 5.1.0 (Apache-2.0); see
[`NOTICE`](https://github.com/yasuomaidana/oxipix/blob/main/crates/oxipix-imgproc/NOTICE).
