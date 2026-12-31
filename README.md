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
| `erode_with_border` with `Border::Empty` (pixels outside the picture count as 0) | `cv::erode` with `BORDER_CONSTANT` and `borderValue` 0 |
| `open`, `close`, `top_hat`, `black_hat`, `gradient` | `cv::morphologyEx` |
| `edge_band` (the band along the edge of a mask, from an outer and an inner width) | - |

### Detection (`imgproc`)

| oxipix | OpenCV |
|---|---|
| `canny::canny` (includes a Gaussian blur, sigma 1.4) | `cv::GaussianBlur` + `cv::Canny` |
| `canny::canny_from_gradients` | `cv::Canny` (derivative input) |
| `contours::find_contours` | `cv::findContours` |
| `contours::approx_poly_dp` | `cv::approxPolyDP` |
| `contours::contour_area`, `contours::bounding_rect` | `cv::contourArea`, `cv::boundingRect` |
| `components::connected_components_with_stats` | `cv::connectedComponentsWithStats` |
| `thin::thin_regions` (parts of a mask, and gaps in it, thinner than a width) | - |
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
| `coverage::{coverage, coverage_samples}` (mean weighted by alpha and pixels above a threshold, per channel, 8 or 16 bits, with a mask) | - |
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
| `hough_lines_with` (`LineParams`: steps, range of angles, threshold; returns the votes too) | `cv::HoughLines` with `rho`, `theta`, `min_theta` and `max_theta` |
| `hough_sharpness` (sum of the squared votes per angle, for the tilt of a page) | none |
| `hough_circles` | `cv::HoughCircles` (`HOUGH_GRADIENT`) |

The lines, their votes and their order equal the official builds of OpenCV 5.1.0 on arm64 and x86_64. Between
the two single votes can differ, because OpenCV's do.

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
| `hough_lines` (with `imgproc`) | standard Hough lines of a resident grey edge picture, equal to the CPU |
| `hough_circles` (with `imgproc`) | gradient-method Hough circles of a resident grey picture, equal to the CPU |
| `GpuOp`, `Convolve3x3`, `WarpPerspective`, `Undistort`, `GaussianBlur`, `Filter2d`, `Canny`, `Laplacian`, `EqualizeHist`, `Clahe` and `Bilateral` (with `imgproc`) | the chainable operations and their CPU twins |
| `cpu::{convolve3x3, warp_perspective}` | single-threaded CPU reference and fallback |
| `shaders` | the WGSL sources |

wgpu runs on Metal, Vulkan or DX12; these are not OpenCV's CUDA or OpenCL modules.

### Mosaic (`mosaic`)

| oxipix | What it does |
|---|---|
| `unwarp_quad_rgba` | straighten a quadrilateral into a rectangle |
| `auto_dewarp_dominant_quad` | crop to the bounding box of the dominant page |
| `detect_strip_overlap_zmad`, `estimate_orthogonal_drift_ecc`, `OverlapAxis` | strip registration |
| `find_strip_overlap`, `StripOverlap`, `OverlapRefusal` | strip registration that says how sure it is, or why two strips do not belong together |
| `stitch_pair_vertical`, `stitch_pair_horizontal`, `stitch_frames_feathered` | stitching at known offsets |
| `stitch_panorama`, `try_stitch_panorama` | feature-based panorama (roughly the job of `cv::Stitcher`, much simpler) |
| `rgb_to_luma_u8`, `rgba_to_luma_vec`, `map_rgb_channels`, `map_rgb_planes`, `map_rgba_channels`, `MosaicError` | helpers |

### Vectorize (`vectorize`)

| oxipix | What it does |
|---|---|
| `vectorize_rgba_to_svg`, `VectorizeConfig` | raster to SVG |
| `otsu_threshold`, `trace_moore_neighbor_contours` | binarise and trace (the contours of `cv::findContours`) |
| `approx_closed_polygon` | simplification of a closed contour (`cv::approxPolyDP`) |
| `simplify_rdp`, `perpendicular_distance` | Ramer-Douglas-Peucker simplification of an open line |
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
| `fft` | yes | `imgproc::template::match_template`, `imgproc::phase` and `mosaic::estimate_orthogonal_drift_ecc`, the functions that need a Fourier transform (enables `imgproc`) | no |

With `parallel`, these split large outputs (262,144 elements and up; the crops and the stitching of `mosaic` from
1,048,576 bytes and its overlap search from 131,072 samples) into bands on the rayon pool: box and Gaussian blur,
median, bilateral, `filter2d`, `pyr_down`, `pyr_up`, sharpening, CLAHE, the warps, `remap`, `undistort`, connected
components, the FFTs behind `match_template` and `phase_correlate`, the upright crops, the overlap search and the
stitching of `mosaic`, and, from 262,144 pixels, `rgba_to_luma_vec`, `map_rgb_channels`, `map_rgba_channels` and
`map_rgb_planes` (the closure itself runs on the calling thread); functions built on them benefit in those stages.
Results are the same with and without it. Choose the thread count with
`rayon::ThreadPoolBuilder::new().num_threads(n).build()?.install(|| ..)`.

On Apple targets `parallel` runs the small, fast kernels on a dedicated spin-then-park pool instead of rayon. Box
blur, `unsharp_mask`, `hough_lines` and the warps use it only when they are called from outside a rayon pool, and all
of them but the warps only when the global pool is not limited to fewer threads than the machine has. That pool is the
only place with `Box::leak` in the band code, and its `unsafe` is contained as ADR-0006 requires; the code that fills
buffers without zeroing them, in `oxipix-imgproc` and `oxipix-core`, has `unsafe` too, with and without the pool.
Disable the pool with `default-features = false` (re-enable `mosaic`, `vectorize`, `imgproc` and `fft` as needed) and
the bands take the portable rayon path; the pool code is then not compiled.

Without `fft` (`main` only; for example `default-features = false, features = ["imgproc", "mosaic"]`) the functions in its
row are absent, and `zaft` with its dependencies (`novtb`, `core_affinity` and, on Windows, `winapi` with prebuilt import
libraries) is not in the dependency tree. No other result changes.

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
> below 8 at the start of the run and 5.4 at the end. Nothing here is measured on x86_64.

**Short version: OpenCV is still faster on most of what was measured.** Of 26 rows with comparable timings (the ORB row
is excluded, `find_contours` was not measured), oxipix is within 1.05x of OpenCV or faster on **10 on one thread** and
**8 on all threads**; it is slower on 16 and 18. In the size sweep it is within 1.05x or faster in 10 of 24 cells on one
thread and 5 of 24 on all threads. Some of these rows are `not checked`. The largest gaps are the median filter (5.5x to
12x in the size sweep; 7.3x on one thread and 34x on all threads on the small photograph), the distance transform (3.9x
on all threads), erosion (3.7x), bilateral filtering (3.7x on one thread) and, on all threads, the unthreaded
`convert_scale` (5.75x). `pyr_down`, FAST and FAST + BRIEF + matching, the slowest rows of the 2026-12-05 table, are now
at or ahead of OpenCV on one thread.

Both sides do the same work: a 5x5 Gaussian window, a bilateral spatial sigma of 2, a Laplacian with the `ksize = 1` stencil (after a 7x7 Gaussian pre-blur on both sides) and the exact Euclidean distance transform (`DIST_MASK_PRECISE`).

Times are median wall-clock milliseconds, without image decoding. `ratio` is oxipix time divided by OpenCV time:
below 1 oxipix is faster, above 1 it is slower. **One thread** is oxipix in a one-thread rayon pool against
`cv::setNumThreads(1)`, both allocating a fresh output on every call. **All threads** is oxipix with `parallel` on the
default rayon pool against OpenCV's default 8 threads; there OpenCV reuses its output buffer and oxipix allocates one.
Kernels without a threaded path, and outputs under 262,144 elements, run on one thread in both columns. The measured
oxipix source is commit `3834b7c` (0.2.1, without the optional fat-LTO build).

**Output fingerprint** is not a speed verdict. It compares only the output size and mean value (within 2 grey levels or
5 %), or the element count (within 25 %; 35 % for matches). `match` is therefore not pixel-for-pixel parity. `not
checked` means the harness has no fingerprint for that result (a float map, a list, a number, or an `Option` wrapper),
so equal work is not confirmed.

**Speed (5 %)** is derived from the two ratios of a row alone: `faster` if both are below 1.0, otherwise `parity` if both
are at most 1.05, otherwise `slower:` followed by the ratios above 1.05 (`1T` is one thread, `all` is all threads). `-`
means not measured.

### Tutorial-sized inputs (ms)

| Operation (oxipix / OpenCV) | Input | 1 thread: oxipix | OpenCV | ratio | All threads: oxipix | OpenCV | ratio | Speed (5 %) | Output fingerprint |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| `arith::add_weighted` / `addWeighted` | 320x240 RGB | 0.064 | 0.038 | 1.68 | 0.064 | 0.022 | 2.91 | slower: 1T 1.68, all 2.91 | not checked (a) |
| `arith::convert_scale` / `convertTo` | 600x400 RGB | 0.136 | 0.064 | 2.12 | 0.138 | 0.024 | 5.75 | slower: 1T 2.12, all 5.75 | match |
| `quality::psnr` / PSNR | 868x600 grey | 0.018 | 0.147 | 0.12 | 0.019 | 0.093 | 0.20 | faster | not checked (a, b) |
| `quality::ssim` / SSIM, 11x11 | 868x600 grey | 5.549 | 3.080 | 1.80 | 5.560 | 3.086 | 1.80 | slower: 1T 1.80, all 1.80 | not checked (a, b) |
| `features::fast` / `FAST` | 868x600 grey | 0.280 | 0.574 | 0.49 | 0.222 | 0.565 | 0.39 | faster | match (c); indicative, measured under load |
| `orb::orb_detect_and_compute` / `ORB` | 868x600 grey | 3.835 | 5.690 | 0.67 | 3.498 | 6.132 | 0.57 | faster | match (d); indicative, measured at a load of 28 |
| FAST + BRIEF + matching / same | 868x600 vs 856x593 grey | 2.091 | 2.362 | 0.89 | 1.554 | 2.310 | 0.67 | faster | match (e) |
| `warp::warp_perspective` / `warpPerspective` | 640x480 RGB | 0.887 | 0.590 | 1.50 | 0.272 | 0.132 | 2.06 | slower: 1T 1.50, all 2.06 | match |
| `otsu_level` + `threshold_binary` / `THRESH_OTSU` | 384x303 grey | 0.036 | 0.030 | 1.20 | 0.037 | 0.032 | 1.16 | slower: 1T 1.20, all 1.16 | match |
| `threshold::in_range_hsv` / `cvtColor` + `inRange` | 320x240 RGB | 0.318 | 0.125 | 2.54 | 0.283 | 0.125 | 2.26 | slower: 1T 2.54, all 2.26 | match |
| `equalize::equalize_hist` / `equalizeHist` | 868x600 grey | 0.331 | 0.255 | 1.30 | 0.327 | 0.530 | 0.62 | slower: 1T 1.30 | match |
| `morph::erode` 5x5 / `erode` | 384x303 grey | 0.037 | 0.010 | 3.70 | 0.037 | 0.010 | 3.70 | slower: 1T 3.70, all 3.70 | match |
| `morph::top_hat` 7x7 / `morphologyEx` | 384x303 grey | 0.069 | 0.028 | 2.46 | 0.070 | 0.028 | 2.50 | slower: 1T 2.46, all 2.50 | match |
| `distance::euclidean` / `distanceTransform` | 384x303 mask | 0.993 | 0.629 | 1.58 | 0.982 | 0.251 | 3.91 | slower: 1T 1.58, all 3.91 | not checked (a) |
| `contours::find_contours` / `findContours` | 560x420 mask | not measured | 0.158 | - | not measured | 0.132 | - | - | - |
| `blur::box_blur` 5x5 / `blur` | 451x300 RGB | 0.230 | 0.239 | 0.96 | 0.112 | 0.239 | 0.47 | faster | match |
| `blur::gaussian_blur` 1.1 / `GaussianBlur` | 451x300 RGB | 0.229 | 0.198 | 1.16 | 0.112 | 0.080 | 1.40 | slower: 1T 1.16, all 1.40 | match |
| `median::median_blur` 5x5 / `medianBlur` | 451x300 RGB | 3.238 | 0.442 | 7.33 | 3.238 | 0.096 | 33.73 | slower: 1T 7.33, all 33.73 | match |
| `bilateral::bilateral_filter` d=5 / `bilateralFilter` | 451x300 RGB | 3.004 | 0.807 | 3.72 | 0.683 | 0.437 | 1.56 | slower: 1T 3.72, all 1.56 | match |
| `filter2d::filter2d` 5x5 / `filter2D` | 451x300 RGB | 0.789 | 0.662 | 1.19 | 0.285 | 0.662 | 0.43 | slower: 1T 1.19 | match |
| Gaussian + `gradient::laplacian` / `Laplacian` | 868x600 grey | 0.803 | 0.734 | 1.09 | 0.659 | 0.463 | 1.42 | slower: 1T 1.09, all 1.42 | match |
| `gradient::sobel_x` + `scale_abs` / `Sobel` | 868x600 grey | 0.098 | 0.142 | 0.69 | 0.098 | 0.141 | 0.70 | faster | match |
| `canny::canny` / `GaussianBlur` + `Canny` | 868x600 grey | 1.817 | 2.260 | 0.80 | 1.728 | 0.702 | 2.46 | slower: all 2.46 | match |
| Canny + `hough::hough_lines` / `HoughLines` | 868x600 grey | 6.052 | 6.535 | 0.93 | 6.045 | 2.292 | 2.64 | slower: all 2.64 | match |
| `hough::hough_circles` / `HoughCircles` | 384x303 grey | 0.914 | 3.957 | 0.23 | 0.916 | 1.370 | 0.67 | faster | not checked (a, f) |
| `pyramid::pyr_down` x3 / `pyrDown` | 451x300 RGB | 0.039 | 0.045 | 0.87 | 0.040 | 0.035 | 1.14 | slower: all 1.14 | match |
| `warp::warp_affine` / `warpAffine` | 512x512 RGB | 0.669 | 0.265 | 2.52 | 0.204 | 0.078 | 2.62 | slower: 1T 2.52, all 2.62 | match |
| `template::match_template` SSE / `TM_SQDIFF` | 451x300 vs 40x40 grey | 1.071 | 1.637 | 0.65 | 1.069 | 0.895 | 1.19 | slower: all 1.19 | not checked (a) |

Notes:

- (a) No comparable fingerprint on one or both sides.
- (b) The OpenCV side is the PSNR or SSIM formula written with OpenCV primitives, not a dedicated OpenCV function, and
  the second input is blurred by each side's own library. The PSNR figure is not stable: an optimised build of the same
  code (fat LTO, `target-cpu=native`) measured 0.160 ms instead of 0.022 ms.
- (c) The harness flags this row `mismatch` because another library it measures finds fewer corners; oxipix (2095
  corners) and OpenCV (2091) agree.
- (d) Full ORB on both sides with default parameters; the output is equal to OpenCV's keypoint for keypoint (see the ORB section). The machine was far above the ADR-0006 load limit, so these figures are indicative; the controlled gate figures, for 256x256, 1080p and 4K on three platforms, are in `docs/research/opencv-parity/results/gate/orb.md`.
- (e) Compares the number of matches that agree with the known shift; the BRIEF test patterns differ.
- (f) The circle thresholds do not mean exactly the same in both implementations.

### Size sweep, one thread (ms)

| Operation | 640x480: oxipix / OpenCV (ratio) | 1920x1080 | 3840x2160 |
|---|---:|---:|---:|
| Gaussian blur 1.1, RGB | 0.501 / 0.435 (1.15) | 3.353 / 2.905 (1.15) | 13.866 / 12.069 (1.15) |
| Sobel x, grey | 0.059 / 0.087 (0.68) | 0.368 / 0.541 (0.68) | 1.901 / 2.394 (0.79) |
| Canny with blur, grey | 1.034 / 1.279 (0.81) | 5.950 / 6.801 (0.87) | 25.494 / 33.673 (0.76) |
| Median 5x5, RGB | 7.128 / 0.925 (7.71) | 48.313 / 5.797 (8.33) | 195.231 / 26.815 (7.28) |
| Erode 5x5, grey | 0.077 / 0.025 (3.08) | 0.462 / 0.175 (2.64) | 2.105 / 0.725 (2.90) |
| Bilateral d=5, RGB | 6.799 / 1.820 (3.74) | 46.642 / 12.959 (3.60) | 188.023 / 50.777 (3.70) |
| Warp affine, RGB | 0.739 / 0.307 (2.41) | 4.938 / 4.750 (1.04) | 22.011 / 9.098 (2.42) |
| pyrDown, RGB (g) | 0.055 / 0.071 (0.77) | 0.335 / 0.606 (0.55) | 2.442 / 2.503 (0.98) |

### Size sweep, all threads (ms)

| Operation | 640x480: oxipix / OpenCV (ratio) | 1920x1080 | 3840x2160 |
|---|---:|---:|---:|
| Gaussian blur 1.1, RGB | 0.215 / 0.161 (1.34) | 0.932 / 0.825 (1.13) | 3.299 / 3.734 (0.88) |
| Sobel x, grey | 0.059 / 0.086 (0.69) | 0.370 / 0.431 (0.86) | 1.960 / 1.834 (1.07) |
| Canny with blur, grey | 1.041 / 0.460 (2.26) | 5.155 / 2.561 (2.01) | 20.020 / 10.569 (1.89) |
| Median 5x5, RGB | 2.428 / 0.205 (11.84) | 14.832 / 1.495 (9.92) | 63.251 / 11.451 (5.52) |
| Erode 5x5, grey | 0.078 / 0.025 (3.12) | 0.462 / 0.173 (2.67) | 2.139 / 0.715 (2.99) |
| Bilateral d=5, RGB | 1.441 / 0.764 (1.89) | 10.598 / 2.951 (3.59) | 39.607 / 11.131 (3.56) |
| Warp affine, RGB | 0.223 / 0.083 (2.69) | 1.132 / 1.528 (0.74) | 6.635 / 2.281 (2.91) |
| pyrDown, RGB (g) | 0.056 / 0.030 (1.87) | 0.112 / 0.360 (0.31) | 0.780 / 0.568 (1.37) |

The sweep scales two photographs to each size; the two sides use their own resize filters. Both sides use a 5x5 Gaussian window and a bilateral spatial sigma of 2.
(g) `pyr_down` row: ratios only, from the OXI-130 gate run (`bench/opencv-gate` harness, Apple M3, lower quartile of 9 interleaved rounds, 1080p and 4K, 3 channels, OpenCV 5.1.0; **indicative**: the machine load was 12 to 35, above the ADR-0006 limit of 10). The all-thread ratios use the work-stealing pool with 32 KB stripes. The same run gives r from 0.37 to 1.00 for 1 and 4 channels at every size (1 channel all-thread: 0.66 at 1080p, 0.68 at 4K); the rayon fallback without `apple-pool` misses at 1 channel (1.13 at 1080p). It is bit-exact with `cv::pyrDown`; the sweep row and the 451x300 row above were re-timed on 2026-12-15 at load 6 to 10.6 (`3834b7c`); the 640x480 all-thread cell (2.00, 0.056 ms against 0.028 ms) is a loss that the gate run did not cover and is not explained here.
All sweep rows pass the output fingerprint check.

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
  `hough_lines_with` has no multi-scale mode. Invalid arguments such as a non-positive sigma, an oversized blur
  radius or an even `filter2d` side panic.
- `parallel` is off by default.
- `gpu` takes RGBA8 only. A buffer over the device's storage binding limit, like a missing adapter, falls back to the
  single-threaded CPU reference, not to the `imgproc` kernels.
- With `gpu`, `unwarp_quad_rgba` fills pixels outside the source with white; the CPU warp leaves them transparent black.
- `estimate_orthogonal_drift_ecc` (a historical name; it uses phase correlation) compares a window of at most 512 x 128
  pixels from the middle of the overlap. It returns 0 for overlaps under 4 px, for a weak correlation peak, and for
  drifts of a quarter of the cross extent or more.
- `detect_strip_overlap_zmad` can pick the wrong overlap under a shadow gradient, and it always returns one, also for
  strips that do not belong together. `find_strip_overlap` refuses these. It needs two printed rows in the overlap, strips
  that are not turned or scaled against each other, and cannot tell a true overlap from rows printed exactly alike at
  the end of one strip and the beginning of the next.
- `stitch_panorama` takes flat subjects and frames in order. Neighbours should share at least a quarter of their
  extent; below a fifth it often returns an error. It also returns an error when it sees print that differs between
  two frames in the part that they would share, when that part is small, and when rows repeat so that another offset
  fits nearly as well. It also often refuses photos with strong noise that JPEG has compressed much or the phone has
  smoothed. It can miss a small difference: often a single digit when a whole page is in the photo, at any size, now
  and then a whole amount, and print that hardly stands out from the noise. So two documents that differ in a digit or
  an amount can be joined, and in noisy photos of faded print two receipts of one shop with the same header although
  all goods differ. It cannot tell a true overlap from rows printed exactly alike at the end of one photo and
  the start of the next.
- `auto_dewarp_dominant_quad` crops to the bounding box of the largest outer contour; it does not estimate a
  perspective quad.
- `vectorize_rgba_to_svg` leaves out dots and straight lines one cell wide: their polygons have fewer than three points.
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
