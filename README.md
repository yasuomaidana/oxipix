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
| `stitch_pair_vertical`, `stitch_pair_horizontal`, `stitch_frames_feathered` | stitching at known offsets |
| `stitch_panorama` | feature-based panorama (roughly the job of `cv::Stitcher`, much simpler) |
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

The numbers of this section are generated, not typed. `comparisons/opencv-gate/table.py` computes them from the stored
results of one run of the [`opencv-gate` workflow](https://github.com/yasuomaidana/oxipix/blob/main/comparisons/README.md) on GitHub-hosted runners, and CI fails
when the text between the two markers below differs from those results. The caption names the run, the commit, the
processors, the OpenCV version, the day and the load.

How to read the table:

- A ratio is oxipix time divided by OpenCV time, computed from the unrounded times: below 1 oxipix is faster, above 1
  it is slower.
- **1T** is oxipix in a one-thread rayon pool against `cv::setNumThreads(1)`, in process CPU time. **all** is oxipix
  with `parallel` against OpenCV's default threads, in wall-clock time. It covers every way the harness calls a
  kernel with all threads: inside a rayon pool, from outside any pool and, for the median filter and `remap`, with
  calls 2 ms apart.
- Each kernel is measured at several picture sizes between 256x256 and 3840x2160 (column `Sizes`); the `page_*`
  kernels on A4 pages at 150 and 300 dpi and on a 12 MP photo, with the parameters of a document pipeline. Every
  cell, with both times, is in
  [`main.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/research/opencv-parity/results/gate/main.md).
- A time is the lower quartile of at least 9 interleaved rounds, and a round is the median of up to 30 samples. Both
  sides read the same input bytes and allocate a fresh output on every call; the `*_into` kernels write into a
  picture that both sides keep from call to call. Image decoding is not timed.
- A cell **passes** at a ratio of at most 1.05. A cell above 1.05 is measured a second time. It is a **miss**, in
  bold, unless the second time is at most 1.05; then it is **unconfirmed**, marked `?`, which is neither a pass nor a
  miss, because the better of two measurements is biased towards a pass. A cell at or below 1.05 gets no second
  look, so the counts still lean towards a pass.
- A number of the kernel table is the largest ratio among the cells in the worst state of that build and thread
  setting: a miss if there is one, else an unconfirmed cell, else a pass. In brackets are the cells without a
  verdict: `n/a` (the measured commit lacks the operation), `missing` (no result), `skipped` (left out on that
  platform), `≠` (the two sides did different work), `OpenCV error`. They count as not measured, and the lines under
  "Not measured" name them with the reason. `**error**` is an error of oxipix.
- **Speed (5 %)** takes every timed cell of the kernel on every platform: `faster` if all pass below 1.0, `parity`
  if all pass, otherwise the number of cells in each other state.
- **Output** compares the whole outputs of the `page_*` kernels with OpenCV's against one rule per kernel (identical,
  or every sample within 12 grey levels; the rules are in
  [`accuracy.py`](https://github.com/yasuomaidana/oxipix/blob/main/comparisons/opencv-gate/accuracy.py)). `—` is a kernel without such a rule. Its two
  sides are only checked by a coarse fingerprint (the same size and a mean within 2 grey levels or 5 %, or a count
  within 25 %), which is not pixel-for-pixel parity. `‡` marks a kernel for which OpenCV itself gives two answers,
  one with one thread and one with all.
- `≈` after a name: OpenCV has no single function for it, so its side is the nearest pipeline of several calls, and
  the ratio compares two ways to one result.
- macOS is measured twice: the default build, which has the `apple-pool` feature, and a build without that feature.
- Hosted runners are shared virtual machines. A ratio moves by a few percent from one run to the next, and the jobs
  of one platform can run on different processors (the caption lists them).

<!-- opencv-gate:summary:begin -->
Measured by [`opencv-gate` run 52007808489](https://github.com/yasuomaidana/oxipix/actions/runs/52007808489) on GitHub-hosted runners, oxipix at commit `a73704c`. Generated by `comparisons/opencv-gate/table.py` from `docs/research/opencv-parity/results/gate/main.jsonl`; do not edit by hand.

- **linux-arm64**: processor not recorded; OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-26; 5 jobs; highest load average 3.4.
- **linux-x86_64**: processor not recorded; OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-26; 5 jobs; highest load average 5.1.
- **macos-arm64**: processor not recorded; OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-26; 5 jobs; highest load average 5.8.

Of 74 kernels, **27** are within 1.05 of OpenCV's time or faster in every cell on every platform (26 of them faster in every cell), and **47** have at least one cell above 1.05.

| Platform | 1 thread: cells within 1.05 | All threads: cells within 1.05 | Above 1.05 | Unconfirmed | Other |
|---|---:|---:|---:|---:|---|
| macOS arm64, `apple-pool` | 285 of 333 | 484 of 538 | 84 | 18 | 0 |
| macOS arm64 | 308 of 333 | 473 of 538 | 81 | 9 | 0 |
| Linux arm64 | 319 of 333 | 494 of 538 | 58 | 0 | 0 |
| Linux x86_64 | 256 of 333 | 378 of 538 | 236 | 1 | 0 |

| Kernel | Sizes | macOS arm64, `apple-pool`: 1T | macOS arm64, `apple-pool`: all | macOS arm64: 1T | macOS arm64: all | Linux arm64: 1T | Linux arm64: all | Linux x86_64: 1T | Linux x86_64: all | Speed (5 %) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `add_weighted_37` | 5 | 1.04 | 0.77 | 0.81 | 1.08 ? | 0.79 | 0.83 | **15.92** | **13.45** | slower: 12 of 48 cells |
| `add_weighted_general` | 5 | **1.30** | 1.03 | 0.88 | 1.28 ? | 0.84 | 0.88 | **16.18** | **12.98** | slower: 13 of 48 cells |
| `add_weighted_half` | 5 | 0.88 | 0.75 | 0.35 | 0.72 | 0.29 | 0.80 | 0.63 | 0.95 | faster |
| `approx_poly` | 6 | 0.21 | 0.21 | 0.21 | 0.21 | 0.31 | 0.31 | 0.38 | 0.39 | faster |
| `approx_poly_dense` | 2 | 0.27 | 0.31 | 0.30 | 0.31 | 0.41 | 0.41 | 0.46 | 0.46 | faster |
| `bilateral_gray` | 5 | 0.67 | 1.04 | 0.72 | 1.03 | 0.68 | **1.19** | **2.41** | **1.31** | slower: 14 of 48 cells |
| `bilateral_rgb` | 5 | 0.95 | 1.01 | 0.94 | 0.98 | 0.65 | 0.65 | **3.78** | **2.74** | slower: 12 of 48 cells |
| `canny` | 6 | 0.56 | 0.56 | 0.38 | 0.54 | 0.42 | 0.75 | 1.053 ? | **1.18** | slower: 3 of 72 cells |
| `canny_hough` | 6 | 1.13 ? | 0.71 | 0.60 | 0.996 | 0.63 | 0.86 | **1.82** | **1.70** | slower: 15 of 72 cells |
| `clahe` | 2 | 0.82 | **1.54** | 0.82 | **1.52** | **1.08** | **2.87** | 0.82 | **1.42** | slower: 11 of 24 cells |
| `contours_dense` | 2 | 0.33 | 0.32 | 0.31 | 0.29 | 0.39 | 0.36 | 0.50 | 0.48 | faster |
| `contours_external` | 6 | 0.50 | 0.49 | 0.51 | 0.48 | 0.41 | 0.41 | 0.52 | 0.50 | faster |
| `contours_tree` | 6 | 0.73 | 0.73 | 0.74 | 0.73 | 0.66 | 0.66 | 0.92 | 0.83 | faster |
| `convert_scale` | 6 | 1.13 ? | 0.86 | 0.54 | 0.92 | 0.76 | **1.92** | 0.98 | 0.65 | slower: 1 of 56 cells |
| `distance_blobs` | 6 | 0.52 | 0.78 | 0.52 | 0.80 | 0.70 | 0.79 | 0.51 | 0.77 | faster |
| `distance_coins` | 6 | 0.60 | 0.75 | 0.59 | 0.72 | 0.70 | 0.81 | 0.55 | 0.78 | faster |
| `equalize_hist` | 6 | **1.23** | 0.68 | 0.67 | 0.68 | 0.94 | 0.89 | **1.13** | **1.13** | slower: 3 of 56 cells |
| `fast` | 2 | 0.61 | 0.40 | 0.62 | 0.39 | 0.56 | 0.42 | 0.91 | 0.40 | faster |
| `filter2d_box_gray` | 5 | 0.37 | 0.36 | 0.37 | 0.34 | 0.23 | 0.23 | 0.85 | 0.85 | faster |
| `filter2d_box_rgb` | 5 | 0.27 | 0.22 | 0.22 | 0.26 | 0.17 | 0.17 | 0.60 | 0.60 | faster |
| `filter2d_sharpen_rgb` | 5 | 0.67 | 0.55 | 0.56 | 0.70 | 0.36 | 0.36 | 0.86 | 0.85 | faster |
| `gaussian10_rgb` | 6 | 0.48 | 0.90 | 0.36 | 0.90 | 0.27 | 1.02 | 0.90 | **1.69** | slower: 6 of 72 cells |
| `gaussian11r2_rgb` | 6 | 0.56 | 0.96 | 0.37 | 0.91 | 0.27 | 1.02 | 0.90 | **1.68** | slower: 8 of 72 cells |
| `gaussian14_gray` | 6 | 0.39 | 0.81 | 0.32 | 0.79 | 0.26 | 0.91 | 0.80 | **1.18** | slower: 4 of 72 cells |
| `hough_circles` | 5 | 0.27 | 0.40 | 0.26 | 0.39 | 0.34 | 0.72 | 0.65 | **1.06** | slower: 2 of 48 cells |
| `hough_lines` | 6 | 1.01 | 0.67 | 0.70 | 0.76 | 0.78 | 0.83 | **2.05** | **1.98** | slower: 16 of 72 cells |
| `in_range_hsv` | 6 | 1.04 | 0.84 | 0.74 | 0.80 | 0.61 | 0.17 | **1.69** | 0.69 | slower: 1 of 56 cells |
| `laplaciansharpen` | 2 | 0.60 | 0.97 | 0.60 | 0.96 | 0.44 | 0.52 | **1.29** | **1.39** | slower: 6 of 24 cells |
| `match_t128` | 5 | 0.50 | 0.56 | 0.52 | 0.56 | 0.55 | 0.48 | **1.95** | **1.46** | slower: 9 of 48 cells |
| `match_t40` | 5 | 0.69 | 0.60 | 0.66 | 0.59 | 0.69 | 0.52 | **2.49** | **1.56** | slower: 9 of 48 cells |
| `median3_rgb` | 4 | **25.08** | **55.74** | **27.01** | **55.63** | **29.79** | **78.16** | **260.04** | **144.59** | slower: 80 of 80 cells |
| `median5_rgb` | 4 | **8.78** | **20.91** | **8.84** | **20.49** | **7.17** | **20.34** | **407.62** | **141.39** | slower: 80 of 80 cells |
| `morph_blackhat_2` | 5 | 0.90 | 0.75 | 0.84 | 0.74 | 0.91 | 0.63 | **1.17** | 0.86 | slower: 1 of 48 cells |
| `morph_close_2` | 5 | 0.92 | 0.74 | 0.85 | 0.75 | 0.89 | 0.62 | **1.18** | 0.81 | slower: 2 of 48 cells |
| `morph_dilate_15` | 5 | 0.63 | 0.57 | 0.60 | 0.50 | 0.64 | 0.43 | 0.73 | 0.66 | faster |
| `morph_dilate_5` | 5 | **1.10** | 0.67 | 1.03 | 0.69 | 0.85 | 0.56 | 0.94 | 0.81 | slower: 1 of 48 cells |
| `morph_erode_1` | 5 | 0.54 | 0.52 | 0.59 | 0.54 | 0.77 | 0.70 | 0.995 | 0.67 | faster |
| `morph_erode_10` | 5 | 0.75 | 0.65 | 0.75 | 0.66 | 0.80 | 0.54 | 0.99 | 0.83 | faster |
| `morph_erode_15` | 5 | 0.63 | 0.48 | 0.63 | 0.48 | 0.64 | 0.43 | 0.80 | 0.66 | faster |
| `morph_erode_2` | 5 | 0.79 | 0.76 | 0.79 | 0.75 | 0.85 | 0.52 | **1.13** | 0.79 | slower: 1 of 48 cells |
| `morph_erode_25` | 5 | 0.58 | 0.49 | 0.57 | 0.49 | 0.47 | 0.34 | 0.88 | 0.85 | faster |
| `morph_erode_5` | 5 | 1.00 | 0.75 | 0.93 | 0.73 | 0.84 | 0.56 | 0.94 | 0.82 | parity |
| `morph_erode_7` | 5 | 0.75 | 0.65 | 0.70 | 0.65 | 0.78 | 0.50 | 0.91 | 0.80 | faster |
| `morph_gradient_2` | 5 | 0.81 | 0.73 | 0.80 | 0.72 | 0.40 | 0.39 | 0.31 | 0.30 | faster |
| `morph_open_15` | 5 | 0.59 | 0.51 | 0.61 | 0.51 | 0.72 | 0.46 | 0.80 | 0.67 | faster |
| `morph_open_5` | 5 | 0.88 | 0.70 | 0.83 | 0.69 | 0.88 | 0.63 | 0.96 | 0.84 | faster |
| `morph_tophat_15` | 5 | 0.60 | 0.53 | 0.59 | 0.52 | 0.73 | 0.47 | 0.81 | 0.69 | faster |
| `morph_tophat_5` | 5 | 0.88 | 0.69 | 0.87 | 0.66 | 0.89 | 0.63 | 0.97 | 0.86 | faster |
| `otsu` | 5 | 0.79 | 0.79 | 0.79 | 0.79 | 0.99 | 1.02 | **1.17** | 0.996 | slower: 2 of 48 cells |
| `pyrdown_c1` | 4 | 0.92 | 0.89 | 0.95 | **1.36** | 0.91 | 0.88 | 0.60 | 0.74 | slower: 1 of 40 cells |
| `pyrdown_c3` | 4 | 0.76 | 0.92 | 0.79 | **1.09** | 0.55 | 0.61 | 0.74 | 0.79 | slower: 1 of 40 cells |
| `pyrup_c3` | 2 | 0.40 | 0.34 | 0.41 | 0.32 | 0.38 | 0.17 | 0.37 | 0.19 | faster |
| `remap` | 4 | 0.73 | **1.26** | 0.72 | **1.12** | 0.76 | 0.83 | **3.42** | **3.98** | slower: 23 of 80 cells |
| `resize_exact_1_2_c1` | 4 | **1.15** | **1.16** | **1.30** | **1.17** | 0.80 | 0.84 | 0.74 | 0.74 | slower: 9 of 40 cells |
| `resize_exact_1_2_c3` | 4 | 0.74 | 0.80 | 0.74 | 0.80 | 0.34 | 0.30 | 0.83 | 0.69 | faster |
| `resize_exact_2_1_c1` | 4 | **1.91** | **1.21** | **1.36** | **1.28** | 0.74 | 0.68 | 1.03 | **1.20** | slower: 11 of 40 cells |
| `resize_exact_2_1_c3` | 4 | **1.32** | 0.76 | 0.80 | 0.86 | 0.48 | 0.54 | 0.65 | 0.82 | slower: 1 of 40 cells |
| `resize_exact_5_6_c1` | 4 | **2.02** | **1.49** | **1.75** | **1.75** | 0.88 | 0.82 | 0.91 | 1.04 | slower: 17 of 40 cells |
| `resize_exact_5_6_c3` | 4 | **1.28** | 0.84 | 0.93 | 0.90 | 0.35 | 0.34 | 0.46 | 0.75 | slower: 2 of 40 cells |
| `resize_kleidi_1_2_c1` | 4 | **2.04** | **1.35** | **1.72** | **1.55** | **1.27** | 0.91 | 0.88 | 0.98 | slower: 12 of 40 cells |
| `resize_kleidi_1_2_c3` | 4 | **1.94** | **1.20** | **1.14** | **2.08** | 1.04 | **1.14** | 0.91 | 0.60 | slower: 10 of 40 cells |
| `resize_kleidi_2_1_c1` | 4 | **2.06** | **1.21** | **1.09** | **1.73** | **1.08** | 1.02 | 0.46 | 0.60 | slower: 8 of 40 cells |
| `resize_kleidi_2_1_c3` | 4 | **1.06** | 0.94 | 0.85 | 0.85 | 0.83 | 0.94 | 0.70 | 0.65 | slower: 1 of 40 cells |
| `resize_kleidi_3_2_c1` | 4 | 0.93 | 0.996 | 0.68 | **1.06** | 0.71 | 0.86 | 0.47 | 0.73 | slower: 1 of 40 cells |
| `resize_kleidi_3_2_c3` | 4 | **1.29** | 0.79 | 0.94 | 0.88 | 0.77 | 0.83 | 0.83 | 0.81 | slower: 1 of 40 cells |
| `resize_kleidi_3_4_c1` | 4 | **1.37** | 1.08 ? | 0.93 | **1.11** | 0.81 | 0.76 | 0.45 | 0.57 | slower: 2 of 40 cells |
| `resize_kleidi_3_4_c3` | 4 | **1.54** | 0.90 | 0.95 | 0.91 | 0.78 | 0.81 | 0.82 | 0.66 | slower: 2 of 40 cells |
| `sobel_x` | 2 | 0.64 | 0.76 | 0.65 | 0.75 | **1.80** | **2.50** | **8.07** | **9.29** | slower: 10 of 24 cells |
| `ssim` | 6 | 0.94 | 0.77 | 0.94 | 0.77 | 0.43 | 0.26 | 0.31 | 0.23 | faster |
| `undistort` | 2 | 0.88 | 0.57 | 0.82 | 0.57 | **1.14** | 0.67 | **1.56** | 0.72 | slower: 4 of 24 cells |
| `unsharp` | 2 | 0.74 | **1.051** | 0.43 | 1.04 | 0.31 | **1.15** | 0.74 | **2.01** | slower: 6 of 24 cells |
| `warp_affine` | 3 | 0.52 | 0.85 | 0.50 | 0.81 | 0.55 | 0.67 | **5.01** | **4.53** | slower: 9 of 36 cells |
| `warp_blur` | 3 | 0.91 | 0.44 | 0.35 | 0.59 | 0.43 | 0.70 | **1.50** | **1.74** | slower: 7 of 36 cells |
| `warp_perspective` | 3 | 0.55 | 0.74 | 0.52 | 0.74 | 0.61 | 0.66 | **5.62** | **6.31** | slower: 9 of 36 cells |
<!-- opencv-gate:summary:end -->

The kernel names are those of the harness: [`cells.py`](https://github.com/yasuomaidana/oxipix/blob/main/comparisons/opencv-gate/cells.py) lists them with their
sizes, [`cpp/`](https://github.com/yasuomaidana/oxipix/tree/main/comparisons/opencv-gate/cpp) has the OpenCV call of
each and [`src/cases/`](https://github.com/yasuomaidana/oxipix/tree/main/comparisons/opencv-gate/src/cases) the oxipix
call. A number at the end of a `morph_` name is the radius of the window. The `page_*` kernels are the functions of
`imgproc`, `mosaic` and `vectorize` on whole pages; the
[harness README](https://github.com/yasuomaidana/oxipix/blob/main/comparisons/opencv-gate/README.md#pages) has the OpenCV pipeline of each.

**Not measured** by this workflow: `quality::psnr`, `gradient::laplacian`, and ORB, BRIEF and matching on their own.
ORB, phase correlation and the warps have earlier measurements of their own in
[`results/gate/`](https://github.com/yasuomaidana/oxipix/tree/main/docs/research/opencv-parity/results/gate). Earlier
versions of this section had a table timed by hand on one Apple M3 (last at commit `3834b7c`); it had no stored
source and was removed.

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

- Only part of OpenCV is covered, and many kernels are slower than OpenCV in at least one measured cell (the table
  above lists them). Nothing has passed the proposed adoption gate as a release result.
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
- `detect_strip_overlap_zmad` can pick the wrong overlap under a shadow gradient.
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
