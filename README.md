# oxipix

[![crates.io](https://img.shields.io/crates/v/oxipix.svg)](https://crates.io/crates/oxipix)
[![docs.rs](https://docs.rs/oxipix/badge.svg)](https://docs.rs/oxipix)
[![CI](https://github.com/yasuomaidana/oxipix/actions/workflows/ci.yml/badge.svg)](https://github.com/yasuomaidana/oxipix/actions/workflows/ci.yml)
[![MSRV](https://img.shields.io/badge/rustc-1.90%2B-blue.svg)](https://blog.rust-lang.org/)
[![License](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

**Pure-Rust OpenCV-style image processing kernels on [`image`](https://crates.io/crates/image) buffers.**

oxipix aims to replace the OpenCV functions people actually use (filtering, morphology, edges and contours, warps,
features, template matching and more) without a native toolchain: no system OpenCV, no libclang, no C++ compiler.
Optional wgpu acceleration, mosaic stitching and raster-to-vector tracing sit beside the kernels. Capturing documents
from phone photographs is one use of them, not the scope of the project.

**Where it stands:** parity with OpenCV is a goal that has **not been reached**. oxipix covers a part of OpenCV, not
all of it (no codecs, video I/O, GUI, camera calibration or DNN). Where the two are measured side by side, oxipix is
faster in most cells, but a number of kernels are still slower than OpenCV, most of them on Linux x86_64 and some by a
large factor: see [Performance](#performance-against-opencv). The plans that set the scope and the speed bar,
[ADR-0005](https://github.com/yasuomaidana/oxipix/blob/main/docs/adr/0005-opencv-parity-scope.md) and
[ADR-0006](https://github.com/yasuomaidana/oxipix/blob/main/docs/adr/0006-adoption-gate.md), are still **Proposed**.

## Crates

All of them live in this repository and are published together on crates.io.

| Crate | In the facade as | Default | Contents |
|---|---|---|---|
| [`oxipix`](https://github.com/yasuomaidana/oxipix) | - | - | facade that re-exports the crates below |
| [`oxipix-imgproc`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-imgproc) | `oxipix::imgproc` | yes | the OpenCV-style kernels |
| [`oxipix-gpu`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-gpu) | `oxipix::gpu` | no | wgpu convolution, warp and undistortion with CPU fallback |
| [`oxipix-mosaic`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-mosaic) | `oxipix::mosaic` | yes | registration, unwarping, stitching |
| [`oxipix-vectorize`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-vectorize) | `oxipix::vectorize` | yes | tracing to SVG |
| [`oxipix-core`](https://github.com/yasuomaidana/oxipix/tree/main/crates/oxipix-core) | `oxipix::density` (that module only) | yes | pixel density of image files, shared luminance and row bands |

## What exists

Paths are under `oxipix::`. "OpenCV" names the closest counterpart; a name there does not promise identical borders,
rounding, parameters or types. A dash means there is no direct counterpart. Image kernels work on 8-bit `image` buffers.

### Pixel density of a file (`density`, `main` only)

| oxipix | OpenCV |
|---|---|
| `read_density` (PNG `pHYs`, JPEG JFIF; header only) | - |
| `encode_with_density`, `set_density` (PNG, JPEG) | - (`cv::imwrite` has resolution parameters for TIFF only) |

Always available, whatever the features. A PNG stores whole pixels per metre: 300 pixels per inch are stored as 11,811
and read back as exactly 299.9994, or 300 with `Ratio::round`.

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
oxipix = "0.3"
image = { version = "0.25", features = ["png", "jpeg"] }
```

oxipix depends on `image` with default features off, so enable the codecs you need on your own dependency.
Requires Rust 1.90 or newer.

### Features

| Feature | Default | Effect |
|---|---|---|
| `imgproc` | yes | the kernels |
| `mosaic` | yes | registration and stitching (enables `imgproc`) |
| `vectorize` | yes | tracing to SVG |
| `gpu` | no | wgpu acceleration |
| `parallel` | no | threaded kernels (enables `imgproc`) |
| `apple-pool` | yes | on Apple targets, a spinning-then-parking worker pool for `parallel` (enables `imgproc`); no effect elsewhere |
| `fft` | yes | `imgproc::template::match_template`, `imgproc::phase` and `mosaic::estimate_orthogonal_drift_ecc`, the functions that need a Fourier transform (enables `imgproc`) |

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

Without `fft` (for example `default-features = false, features = ["imgproc", "mosaic"]`) the functions in its
row are absent, and `zaft` with its dependencies (`novtb`, `core_affinity` and, on Windows, `winapi` with prebuilt import
libraries) is not in the dependency tree. No other result changes.

## Quickstart

Kernels: blur, find edges, and list the outlines of a mask.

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
Measured by [`opencv-gate` run 52914324555](https://github.com/yasuomaidana/oxipix/actions/runs/52914324555) on GitHub-hosted runners, oxipix at commit `49a4b89`. Generated by `comparisons/opencv-gate/table.py` from `docs/research/opencv-parity/results/gate/main.jsonl`; do not edit by hand.

- **Linux arm64**: Neoverse-N2, 4 threads (5 of 5 jobs); OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-31; 5 jobs; load average before measuring 2.0 to 2.5, highest during a cell 3.5.
- **Linux x86_64**: AMD EPYC 7763 64-Core Processor, 4 threads (2 of 5 jobs); AMD EPYC 9V74 80-Core Processor, 4 threads (1 of 5 jobs); INTEL(R) XEON(R) PLATINUM 8573C, 4 threads (1 of 5 jobs); Intel(R) Xeon(R) 6975P-C, 4 threads (1 of 5 jobs); OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-31; 5 jobs; load average before measuring 2.4 to 2.8, highest during a cell 3.2.
- **macOS arm64**: Apple M1 (Virtual), 3 threads (5 of 5 jobs); OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-31; 5 jobs; load average before measuring 3.4 to 4.0, highest during a cell 4.0.

Timed kernels: 126. Pass (at most 1.05 of OpenCV's time) in every cell on every platform: **78**, of which faster than OpenCV in every cell: 68. With at least one miss or error: **40**. Without a miss, and with at least one cell that is unconfirmed or not measured: 8.

| Build | Threads | Timed cells | pass | unconfirmed | miss | error | not measured |
|---|---|---:|---:|---:|---:|---:|---:|
| macOS arm64 | 1 thread | 516 | 495 | 2 | 4 | 0 | 15 |
| macOS arm64 | all threads | 879 | 826 | 14 | 15 | 0 | 24 |
| macOS arm64, no `apple-pool` | 1 thread | 516 | 495 | 2 | 4 | 0 | 15 |
| macOS arm64, no `apple-pool` | all threads | 879 | 817 | 19 | 19 | 0 | 24 |
| Linux arm64 | 1 thread | 516 | 496 | 1 | 4 | 0 | 15 |
| Linux arm64 | all threads | 879 | 851 | 0 | 4 | 0 | 24 |
| Linux x86_64 | 1 thread | 516 | 454 | 0 | 47 | 0 | 15 |
| Linux x86_64 | all threads | 879 | 798 | 0 | 57 | 0 | 24 |

Whole outputs compared (kernel, size and build): 524; 524 pass, 0 miss, 0 error, 0 not measured.

Not measured:

- time, Linux arm64, no result: `match_t40_masked` 256x256, `match_t40_masked` 451x300, `match_t40_masked` 640x480, `match_t40_masked` 1920x1080, `match_t40_masked` 3840x2160, `match_t128_masked` 256x256, `match_t128_masked` 451x300, `match_t128_masked` 640x480, `match_t128_masked` 1920x1080, `match_t128_masked` 3840x2160
- time, Linux arm64, the two sides did different work: `page_panorama` 1240x1754, `page_panorama` 2480x3508, `page_panorama` 4000x3000, `page_panorama_scene` 1240x1754, `page_panorama_scene` 2480x3508
- time, Linux x86_64, no result: `match_t40_masked` 256x256, `match_t40_masked` 451x300, `match_t40_masked` 640x480, `match_t40_masked` 1920x1080, `match_t40_masked` 3840x2160, `match_t128_masked` 256x256, `match_t128_masked` 451x300, `match_t128_masked` 640x480, `match_t128_masked` 1920x1080, `match_t128_masked` 3840x2160
- time, Linux x86_64, the two sides did different work: `page_panorama` 1240x1754, `page_panorama` 2480x3508, `page_panorama` 4000x3000, `page_panorama_scene` 1240x1754, `page_panorama_scene` 2480x3508
- time, macOS arm64, no result: `match_t40_masked` 256x256, `match_t40_masked` 451x300, `match_t40_masked` 640x480, `match_t40_masked` 1920x1080, `match_t40_masked` 3840x2160, `match_t128_masked` 256x256, `match_t128_masked` 451x300, `match_t128_masked` 640x480, `match_t128_masked` 1920x1080, `match_t128_masked` 3840x2160
- time, macOS arm64, the two sides did different work: `page_panorama` 1240x1754, `page_panorama` 2480x3508, `page_panorama` 4000x3000, `page_panorama_scene` 1240x1754, `page_panorama_scene` 2480x3508
- time, macOS arm64, no `apple-pool`, no result: `match_t40_masked` 256x256, `match_t40_masked` 451x300, `match_t40_masked` 640x480, `match_t40_masked` 1920x1080, `match_t40_masked` 3840x2160, `match_t128_masked` 256x256, `match_t128_masked` 451x300, `match_t128_masked` 640x480, `match_t128_masked` 1920x1080, `match_t128_masked` 3840x2160
- time, macOS arm64, no `apple-pool`, the two sides did different work: `page_panorama` 1240x1754, `page_panorama` 2480x3508, `page_panorama` 4000x3000, `page_panorama_scene` 1240x1754, `page_panorama_scene` 2480x3508
- 28 kernel and size pairs are compared and not timed on purpose: the odd width 1241x1754 and `page_panorama_apart`. They have no row of times.

| Kernel | Sizes | macOS arm64: 1T | macOS arm64: all | macOS arm64, no `apple-pool`: 1T | macOS arm64, no `apple-pool`: all | Linux arm64: 1T | Linux arm64: all | Linux x86_64: 1T | Linux x86_64: all | Speed (5 %) | Output |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `adaptive_threshold` | 5 | 0.63 | 0.56 | 0.63 | 0.55 | 0.74 | 0.67 | 0.60 | 0.58 | faster | — |
| `add_weighted_37` | 5 | 0.80 | 0.86 | 0.83 | 1.13 ? | 0.79 | 0.83 | **16.09** | **13.49** | miss 12, unconfirmed 2 of 48 cells | — |
| `add_weighted_general` | 5 | 0.96 | 0.93 | 0.98 | 1.16 ? | 0.84 | 0.88 | **16.18** | **12.92** | miss 12, unconfirmed 2 of 48 cells | — |
| `add_weighted_half` | 5 | 0.32 | 0.55 | 0.35 | 0.62 | 0.29 | 0.79 | 0.52 | 0.77 | faster | — |
| `approx_poly` | 6 | 0.21 | 0.21 | 0.22 | 0.22 | 0.31 | 0.31 | 0.38 | 0.39 | faster | — |
| `approx_poly_dense` | 2 | 0.31 | 0.31 | 0.30 | 0.30 | 0.41 | 0.41 | 0.34 | 0.34 | faster | — |
| `area_1_2_c1` | 4 | 1.01 | 0.94 | 1.02 | 1.10 ? | 1.03 | 0.87 | 0.996 | 0.61 | unconfirmed 1 of 40 cells | — |
| `area_1_2_c4` | 4 | **1.06** | 1.01 | 1.04 | **1.0503** | 0.88 | 0.90 | 0.75 | 0.81 | miss 2 of 40 cells | — |
| `area_1_4_c1` | 4 | 0.73 | 0.61 | 0.74 | 0.59 | 0.94 | 0.94 | 0.78 | 0.69 | faster | — |
| `area_1_4_c4` | 4 | 1.12 ? | 0.51 | 1.10 ? | 0.98 | 0.71 | 0.29 | 0.52 | 0.46 | unconfirmed 2 of 40 cells | — |
| `area_3_4_c1` | 4 | 0.05 | 0.06 | 0.05 | 0.07 | 0.38 | 0.39 | 0.84 | 0.80 | faster | — |
| `area_3_4_c4` | 4 | 0.22 | 0.27 | 0.21 | 0.28 | 0.64 | 0.62 | 0.49 | 0.47 | faster | — |
| `area_9_20_c1` | 4 | 0.04 | 0.04 | 0.04 | 0.05 | 0.32 | 0.32 | 0.64 | 0.64 | faster | — |
| `area_9_20_c4` | 4 | 0.16 | 0.18 | 0.16 | 0.18 | 0.56 | 0.48 | 0.45 | 0.41 | faster | — |
| `bilateral_gray` | 5 | 0.70 | 1.26 ? | 0.68 | 1.18 ? | 0.68 | **1.21** | **2.45** | **2.36** | miss 14, unconfirmed 4 of 48 cells | — |
| `bilateral_rgb` | 5 | 0.96 | 1.01 | 0.97 | 1.01 | 0.65 | 0.64 | **3.79** | **3.79** | miss 12 of 48 cells | — |
| `canny` | 6 | 0.40 | 0.75 | 0.40 | 0.78 | 0.42 | 0.89 | 0.90 | **1.14** | miss 1 of 72 cells | — |
| `canny_hough` | 6 | 0.45 | 0.65 | 0.48 | 0.68 | 0.64 | 0.83 | 0.65 | 0.68 | faster | — |
| `clahe` | 2 | 0.52 | 1.12 ? | 0.51 | **1.16** | 0.64 | 0.95 | 0.64 | 0.84 | miss 1, unconfirmed 1 of 24 cells | — |
| `contours_dense` | 2 | 0.31 | 0.33 | 0.31 | 0.31 | 0.35 | 0.39 | 0.40 | 0.45 | faster | — |
| `contours_external` | 6 | 0.55 | 0.54 | 0.50 | 0.50 | 0.40 | 0.41 | 0.57 | 0.57 | faster | — |
| `contours_tree` | 6 | 0.76 | 0.76 | 0.78 | 0.78 | 0.69 | 0.69 | 0.96 | 0.86 | faster | — |
| `convert_scale` | 6 | 0.57 | 0.85 | 0.58 | 0.99 | 0.75 | 0.77 | 0.98 | 0.59 | faster | — |
| `distance_blobs` | 6 | 0.53 | 0.64 | 0.53 | 0.69 | 0.69 | 0.79 | 0.53 | 0.75 | faster | — |
| `distance_coins` | 6 | 0.63 | 0.98 | 0.60 | 1.02 | 0.70 | 0.82 | 0.53 | 0.77 | parity | — |
| `equalize_hist` | 6 | 0.70 | 0.65 | 0.73 | 0.70 | 0.94 | 0.89 | 0.98 | 0.99 | faster | — |
| `fast` | 2 | 0.60 | 0.34 | 0.60 | 0.32 | 0.56 | 0.42 | 0.80 | 0.57 | faster | — |
| `filter2d_box_gray` | 5 | 0.35 | 0.37 | 0.36 | 0.37 | 0.23 | 0.23 | 0.61 | 0.61 | faster | — |
| `filter2d_box_rgb` | 5 | 0.22 | 0.22 | 0.23 | 0.23 | 0.17 | 0.17 | 0.50 | 0.37 | faster | — |
| `filter2d_sharpen_rgb` | 5 | 0.57 | 0.64 | 0.56 | 0.67 | 0.36 | 0.36 | 0.77 | 0.64 | faster | — |
| `gaussian10_rgb` | 6 | 0.37 | 0.37 | 0.37 | 0.47 | 0.26 | 0.98 | 0.57 | **1.08** | miss 2 of 72 cells | — |
| `gaussian10_rgb_into` | 6 | 0.38 | 1.01 | 0.38 | 0.99 | 0.26 | 0.99 | 0.63 | **1.24** | miss 2 of 72 cells | — |
| `gaussian11r2_rgb` | 6 | 0.39 | 0.82 | 0.39 | 0.84 | 0.26 | 0.98 | 0.62 | **1.21** | miss 2 of 72 cells | — |
| `gaussian11r2_rgb_into` | 6 | 0.40 | 0.38 | 0.37 | 0.40 | 0.26 | 0.99 | 0.59 | **1.08** | miss 2 of 72 cells | — |
| `gaussian14_gray` | 6 | 0.31 | 0.37 | 0.30 | 0.37 | 0.23 | 0.81 | 0.48 | 0.80 | faster | — |
| `gaussian14_gray_into` | 6 | 0.31 | 0.68 | 0.31 | 0.67 | 0.23 | 0.81 | 0.49 | 0.86 | faster | — |
| `gaussian25_rgb` | 6 | 0.25 | 0.47 | 0.25 | 0.47 | 0.23 | 0.23 | 0.47 | 0.46 | faster | — |
| `gaussian25_rgb_into` | 6 | 0.26 | 0.41 | 0.27 | 0.41 | 0.23 | 0.23 | 0.47 | 0.49 | faster | — |
| `hough_circles` | 5 | 0.25 | 0.44 | 0.26 | 0.44 | 0.34 | 0.80 | 0.67 | **1.17** | miss 2 of 48 cells | — |
| `hough_lines` | 6 | 0.51 | 0.59 | 0.51 | 0.61 | 0.78 | 0.80 | 0.61 | 0.54 | faster | — |
| `in_range_hsv` | 6 | 0.77 | 0.87 | 0.74 | 0.83 | 0.61 | 0.17 | **1.20** | 0.55 | miss 1 of 56 cells | — |
| `laplaciansharpen` | 2 | 0.60 | 1.17 ? | 0.60 | 1.13 ? | 0.44 | 0.52 | **1.29** | **1.60** | miss 6, unconfirmed 3 of 24 cells | — |
| `match_t128` | 5 | 0.52 | 0.58 | 0.54 | 0.56 | 0.56 | 0.49 | **1.68** | **1.21** | miss 6 of 48 cells | — |
| `match_t128_masked` | 5 | missing | missing | missing | missing | missing | missing | missing | missing | not measured 48 of 48 cells | — |
| `match_t40` | 5 | 0.65 | 0.62 | 0.63 | 0.55 | 0.70 | 0.55 | **2.19** | **1.56** | miss 9 of 48 cells | — |
| `match_t40_masked` | 5 | missing | missing | missing | missing | missing | missing | missing | missing | not measured 48 of 48 cells | — |
| `median3_rgb` | 4 | 0.98 | **1.46** | 1.01 | **1.51** | 0.93 | 0.99 | 0.69 | 0.57 | miss 12, unconfirmed 1 of 80 cells | — |
| `median5_rgb` | 4 | 0.44 | 0.60 | 0.45 | 0.60 | 0.47 | 0.47 | 0.53 | 0.24 | faster | — |
| `morph_blackhat_2` | 5 | 0.81 | 0.72 | 0.82 | 0.91 | 0.91 | 0.61 | **1.09** | 0.75 | miss 1 of 48 cells | — |
| `morph_close_2` | 5 | 0.84 | 0.74 | 0.86 | 0.92 | 0.89 | 0.61 | **1.16** | 0.74 | miss 1 of 48 cells | — |
| `morph_dilate_15` | 5 | 0.61 | 0.47 | 0.60 | 0.70 | 0.64 | 0.41 | 0.78 | 0.66 | faster | — |
| `morph_dilate_5` | 5 | 1.01 | 0.73 | **1.06** | 0.73 | 0.84 | 0.55 | 0.95 | 0.74 | miss 1 of 48 cells | — |
| `morph_erode_1` | 5 | 0.61 | 0.51 | 0.61 | 0.53 | 0.79 | 0.69 | **1.06** | 0.62 | miss 1 of 48 cells | — |
| `morph_erode_10` | 5 | 0.72 | 0.60 | 0.73 | 0.78 | 0.79 | 0.50 | 0.96 | 0.80 | faster | — |
| `morph_erode_15` | 5 | 0.67 | 0.49 | 0.68 | 0.66 | 0.63 | 0.41 | 0.79 | 0.67 | faster | — |
| `morph_erode_2` | 5 | 0.90 | 0.73 | 0.89 | 0.74 | 0.85 | 0.50 | **1.15** | 0.71 | miss 1 of 48 cells | — |
| `morph_erode_25` | 5 | 0.55 | 0.46 | 0.55 | 0.46 | 0.42 | 0.32 | 0.84 | 0.79 | faster | — |
| `morph_erode_5` | 5 | **1.24** | 0.69 | **1.27** | 0.68 | 0.83 | 0.55 | 0.94 | 0.73 | miss 2 of 48 cells | — |
| `morph_erode_7` | 5 | 0.85 | 0.65 | 0.83 | 0.65 | 0.78 | 0.49 | 0.87 | 0.71 | faster | — |
| `morph_gradient_2` | 5 | 0.82 | 0.70 | 0.82 | 0.71 | 0.42 | 0.39 | 0.36 | 0.32 | faster | — |
| `morph_open_15` | 5 | 0.58 | 0.52 | 0.57 | 0.61 | 0.71 | 0.44 | 0.79 | 0.70 | faster | — |
| `morph_open_5` | 5 | 0.95 | 0.69 | 0.94 | 0.68 | 0.88 | 0.62 | 0.98 | 0.76 | faster | — |
| `morph_tophat_15` | 5 | 0.60 | 0.45 | 0.58 | 0.49 | 0.72 | 0.45 | 0.79 | 0.70 | faster | — |
| `morph_tophat_5` | 5 | 0.95 | 0.77 | 0.95 | 0.78 | 0.88 | 0.62 | 0.96 | 0.78 | faster | — |
| `otsu` | 5 | 0.78 | 0.78 | 0.77 | 0.80 | 0.98 | 1.02 | 0.90 | 0.92 | parity | — |
| `page_box15` | 3 | 0.44 | 0.24 | 0.43 | 0.27 | 0.66 | 0.23 | 0.77 | 0.45 | faster | pass |
| `page_clahe` | 3 | 0.53 | 0.79 | 0.53 | 0.79 | 0.65 | 0.86 | 0.62 | 0.76 | faster | pass |
| `page_close1` | 3 | 0.82 | 0.45 | 0.90 | 0.38 | 0.78 | 0.07 | **1.08** | 0.09 | miss 1 of 36 cells | pass |
| `page_components4` | 3 | 0.20 | 0.33 | 0.20 | 0.32 | 0.29 | 0.56 | 0.21 | 0.41 | faster | pass |
| `page_components8` | 3 | 0.23 | 0.39 | 0.23 | 0.40 | 0.38 | 0.63 | 0.29 | 0.50 | faster | pass |
| `page_contours` | 3 | 0.48 | 0.46 | 0.51 | 0.46 | 0.47 | 0.47 | 0.58 | 0.59 | faster | pass |
| `page_crop` ≈ | 3 | 1.01 | 1.06 ? | 1.01 | 1.07 ? | 1.05004 ? | 0.29 | 1.01 | 0.52 | unconfirmed 3 of 36 cells | pass |
| `page_dewarp` ≈ | 3 | 0.57 | 0.57 | 0.57 | 0.57 | 0.67 | 0.69 | 0.80 | 0.83 | faster | pass |
| `page_dhash` ≈ | 3 | 0.08 | 0.08 | 0.08 | 0.08 | 0.11 | 0.11 | 0.13 | 0.13 | faster | pass |
| `page_drift` ≈ | 3 | 0.99 | 0.81 | 0.99 | 1.08 ? | 0.86 | 0.54 | 1.01 | 0.99 | unconfirmed 2 of 36 cells | pass |
| `page_gray` | 3 | 0.88 | **1.42** | 0.88 | **1.29** | 0.81 | 0.84 | 0.71 | 0.75 | miss 6, unconfirmed 2 of 36 cells | pass |
| `page_hough` | 3 | 0.48 | 0.50 | 0.44 | 0.63 | 0.76 | 0.79 | 0.57 | 0.48 | faster | pass |
| `page_laplacian` | 3 | 0.60 | 0.83 | 0.61 | 0.83 | 0.44 | 0.51 | **1.42** | **1.46** | miss 6 of 36 cells | pass |
| `page_measures` | 3 | 1.02 | 0.996 | 1.05 | 1.05 | 0.53 | 0.53 | 0.54 | 0.55 | parity | pass |
| `page_median3` | 3 | 1.02 | **1.23** | 1.04 | **1.09** | 0.92 | 0.90 | 0.75 | 0.36 | miss 4, unconfirmed 5 of 36 cells | pass |
| `page_open1` | 3 | 0.75 | 0.32 | 0.79 | 0.40 | 0.77 | 0.07 | 1.02 | 0.09 | parity | pass |
| `page_otsu` | 3 | 0.78 | 0.79 | 0.79 | 0.79 | 0.996 | 1.04 | 0.88 | 0.94 | parity | pass |
| `page_otsu_level` | 3 | 0.77 | 0.85 | 0.76 | 0.85 | 0.998 | 0.998 | 0.87 | 0.88 | faster | pass |
| `page_otsu_vectorize` | 3 | 0.76 | 0.81 | 0.75 | 0.81 | 0.998 | 0.999 | 0.87 | 0.87 | faster | pass |
| `page_overlap` ≈ | 3 | 0.11 | 0.12 | 0.12 | 0.13 | 0.12 | 0.12 | 0.09 | 0.05 | faster | pass |
| `page_panorama` ≈ | 3 | ≠ | ≠ | ≠ | ≠ | ≠ | ≠ | ≠ | ≠ | not measured 36 of 36 cells | pass |
| `page_panorama_apart` ≈ | 0 |  |  |  |  |  |  |  |  | not timed | pass |
| `page_panorama_scene` ≈ | 3 | **2.98** (2 ≠) | **4.10** (4 ≠) | **2.91** (2 ≠) | **4.18** (4 ≠) | **2.41** (2 ≠) | **4.39** (4 ≠) | **3.68** (2 ≠) | **5.37** (4 ≠) | miss 12, not measured 24 of 36 cells | pass |
| `page_phash` ≈ | 3 | 0.36 | 0.28 | 0.38 | 0.30 | 0.43 | 0.31 | 0.51 | 0.51 | faster | pass |
| `page_planes` ≈ | 3 | 0.94 | 0.88 | 0.90 | 0.87 | 0.82 | 0.49 | 0.84 | 0.51 | faster | pass |
| `page_resize_1_2` | 3 | 0.92 | 1.08 ? | 0.92 | **1.12** | 0.92 | 0.93 | 0.77 | 0.81 | miss 1, unconfirmed 2 of 36 cells | pass |
| `page_resize_2_1` | 2 | 0.63 | 0.81 | 0.60 | 0.98 | 0.83 | 0.94 | 0.77 | 0.76 | faster | pass ‡ |
| `page_resize_3_2` | 2 | 1.02 | 0.99 | 1.01 | 1.01 | 0.79 | 0.90 | 0.71 | 0.75 | parity | pass |
| `page_skew` | 3 | 0.60 | 0.79 | 0.60 | 0.89 | 0.75 | 0.78 | 0.87 | 0.95 | faster | pass |
| `page_stitch_across` ≈ | 3 | 0.50 | 0.38 | 0.50 | 0.38 | 0.82 | 0.45 | 0.80 | 0.45 | faster | pass |
| `page_stitch_down` ≈ | 3 | 0.90 | 0.84 | 0.91 | 0.85 | 0.98 | 0.78 | **1.10** | 0.57 | miss 1 of 36 cells | pass |
| `page_stitch_frames` ≈ | 3 | 0.66 | 0.98 | 0.66 | 0.98 | 0.81 | 0.62 | 0.82 | 0.48 | faster | pass |
| `page_undistort` | 3 | 0.86 | 0.39 | 0.90 | 0.39 | **1.06** | 0.57 | **1.53** | 0.68 | miss 4 of 36 cells | pass |
| `page_unsharp` ≈ | 3 | 0.47 | 0.38 | 0.47 | 0.43 | 0.24 | 0.18 | 0.28 | 0.22 | faster | pass |
| `page_unwarp` | 3 | 0.54 | 0.59 | 0.50 | 0.53 | 0.67 | 0.74 | **1.07** | 1.03 | miss 1 of 36 cells | pass ‡ |
| `page_vectorize` ≈ | 3 | 0.74 | 0.84 | 0.73 | 0.84 | 0.76 | 0.82 | 0.78 | 0.85 | faster | pass |
| `pyrdown_c1` | 4 | 0.97 | 0.97 | 0.99 | **1.68** | 0.93 | 0.88 | 0.69 | 0.85 | miss 2 of 40 cells | — |
| `pyrdown_c3` | 4 | 0.78 | 0.79 | 0.77 | 0.99 | 0.55 | 0.61 | 0.84 | 0.79 | faster | — |
| `pyrup_c3` | 2 | 0.41 | 0.29 | 0.41 | 0.26 | 0.38 | 0.16 | 0.35 | 0.22 | faster | — |
| `remap` | 4 | 0.71 | 1.04 | 0.70 | **1.10** | 0.77 | 0.84 | 0.81 | 0.98 | miss 1 of 80 cells | — |
| `resize_exact_1_2_c1` | 4 | 0.65 | 0.61 | 0.76 | 0.77 | 0.76 | 0.75 | 1.01 | 0.85 | parity | — |
| `resize_exact_1_2_c3` | 4 | 0.23 | 0.34 | 0.22 | 0.35 | 0.22 | 0.24 | 0.65 | 0.58 | faster | — |
| `resize_exact_2_1_c1` | 4 | 0.53 | 0.42 | 0.57 | 0.45 | 0.41 | 0.37 | 0.98 | **1.27** | miss 1 of 40 cells | — |
| `resize_exact_2_1_c3` | 4 | 0.50 | 0.38 | 0.52 | 0.44 | 0.38 | 0.45 | 0.57 | 0.76 | faster | — |
| `resize_exact_5_6_c1` | 4 | 0.34 | 0.27 | 0.34 | 0.30 | 0.28 | 0.26 | 0.94 | **1.24** | miss 1 of 40 cells | — |
| `resize_exact_5_6_c3` | 4 | 0.29 | 0.30 | 0.28 | 0.28 | 0.17 | 0.17 | 0.46 | 0.71 | faster | — |
| `resize_kleidi_1_2_c1` | 4 | **1.07** | 0.94 | **1.09** | 0.92 | 1.02 | 0.89 | 0.70 | 0.67 | miss 2 of 40 cells | — |
| `resize_kleidi_1_2_c3` | 4 | 1.03 | 0.97 | 1.02 | 1.02 | 0.97 | 0.92 | 0.82 | 0.51 | parity | — |
| `resize_kleidi_2_1_c1` | 4 | 1.051 ? | 1.32 ? | 1.07 ? | **1.31** | 0.87 | 0.85 | 0.44 | 0.62 | miss 1, unconfirmed 4 of 40 cells | — |
| `resize_kleidi_2_1_c3` | 4 | 0.83 | 0.77 | 0.84 | 0.84 | 0.83 | 0.91 | 0.65 | 0.67 | faster | — |
| `resize_kleidi_3_2_c1` | 4 | 0.71 | 0.99 | 0.71 | 0.99 | 0.68 | 0.87 | 0.42 | 0.58 | faster | — |
| `resize_kleidi_3_2_c3` | 4 | 0.88 | 0.84 | 0.90 | 0.87 | 0.80 | 0.87 | 0.76 | 0.76 | faster | — |
| `resize_kleidi_3_4_c1` | 4 | 0.92 | 0.81 | 0.99 | 0.87 | 0.79 | 0.75 | 0.49 | 0.62 | faster | — |
| `resize_kleidi_3_4_c3` | 4 | 0.87 | 1.04 | 0.90 | **1.052** | 0.78 | 0.83 | 0.72 | 0.65 | miss 1 of 40 cells | — |
| `sobel_x` | 2 | 0.35 | 0.33 | 0.35 | 0.34 | 0.26 | 0.24 | 0.93 | 0.71 | faster | — |
| `ssim` | 6 | 0.83 | 0.49 | 0.83 | 0.49 | 0.37 | 0.24 | 1.02 | 0.74 | parity | — |
| `undistort` | 2 | 0.83 | 0.62 | 0.83 | 0.63 | **1.14** | 0.68 | **1.56** | 0.60 | miss 4 of 24 cells | — |
| `unsharp` | 2 | 0.43 | 1.09 ? | 0.43 | 1.08 ? | 0.30 | 0.86 | 0.43 | 0.71 | unconfirmed 4 of 24 cells | — |
| `warp_affine` | 3 | 0.46 | 0.72 | 0.46 | 0.73 | 0.58 | 0.68 | 1.03 | 0.86 | parity | — |
| `warp_blur` | 3 | 0.35 | 0.53 | 0.34 | 0.49 | 0.43 | 0.51 | 0.85 | 0.81 | faster | — |
| `warp_blur_into` | 3 | 0.36 | 0.58 | 0.38 | 0.43 | 0.33 | 0.39 | 0.74 | 0.70 | faster | — |
| `warp_perspective` | 3 | 0.51 | 0.64 | 0.51 | 0.64 | 0.61 | 0.65 | 0.93 | 0.89 | faster | — |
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
