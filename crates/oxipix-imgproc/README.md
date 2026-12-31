# oxipix-imgproc

Pure-Rust OpenCV-style image processing kernels on 8-bit [`image`](https://crates.io/crates/image) buffers: filters,
morphology, detection, colour, geometry, features, Hough and quality metrics. No native toolchain. It covers part of
OpenCV, and speed parity is a goal that is not reached yet. Part of [oxipix](https://github.com/yasuomaidana/oxipix#readme), where it is `oxipix::imgproc`.

```toml
[dependencies]
oxipix-imgproc = "0.3"
image = "0.25"
```

| Feature | Default | Effect |
|---|---|---|
| `parallel` | no | Large pictures are processed on the rayon pool |
| `apple-pool` | yes | On Apple targets with `parallel`, short kernels run on a spinning-then-parking pool. Turn it off with `default-features = false` to compile none of the pool's `unsafe` code (ADR-0006) and use the portable rayon path |
| `fft` | yes | `template::match_template` and `phase::phase_correlate`, the functions that need a Fourier transform. Without it they are absent and `zaft` and its dependencies (on Windows, prebuilt import libraries) are not in the tree; `template::{Method, Scores}` stay |

## Example

```rust
use image::{GrayImage, Luma};
use oxipix_imgproc::{canny, median, template};

let picture = GrayImage::from_fn(64, 48, |x, y| Luma([((x * 7 + y * 13) % 251) as u8]));
let denoised = median::median_blur(&picture, 1);
let edges = canny::canny(&denoised, 50.0, 150.0);
let patch = image::imageops::crop_imm(&picture, 10, 12, 8, 8).to_image();
let scores = template::match_template(&picture, &patch, template::Method::Sse).expect("the patch fits");

assert_eq!(edges.dimensions(), (64, 48));
assert_eq!(scores.dimensions(), (57, 41));
```

## Exports

Names are relative to `oxipix_imgproc::`, where each module is also reachable at the top level (`blur`, `warp`, ...).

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
| `threshold::adaptive_threshold` (byte-exact up to `blockSize` 163) | `cv::adaptiveThreshold` (`ADAPTIVE_THRESH_MEAN_C`, `THRESH_BINARY`) |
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
| `resize::{resize, resize_into}` (u8, 1 to 4 channels; `INTER_LINEAR` with `ResizeCompat::Portable` or `KleidiCv`, `INTER_LINEAR_EXACT` with `Exact`; byte-exact) | `cv::resize` |
| `resize::{resize_area, resize_area_into}` (u8, 1 to 4 channels, any ratio; byte-exact with the x86_64 build, within 1 level of the arm64 ones) | `cv::resize` (`INTER_AREA`) |
| `warp::invert_affine` | `cv::invertAffineTransform` |
| `warp::homography` (four point pairs) | `cv::getPerspectiveTransform` |
| `warp::solve8` (8x8 linear system) | - |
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

## Measured against OpenCV

The numbers of this section are generated, not typed. `comparisons/opencv-gate/table.py` computes them from the stored
results of one run of the [`opencv-gate` workflow](https://github.com/yasuomaidana/oxipix/blob/main/comparisons/README.md) on GitHub-hosted runners, and CI fails
when the text between the two markers below differs from those results. The caption names the run, the commit, the
processors, the OpenCV version, the day and the load.

The table has the kernels that measure a function of this crate.

A ratio is oxipix time divided by OpenCV time (below 1 oxipix is faster), **1T** with one thread and **all** with all
threads; the number printed is the worst over the picture sizes. A cell passes at 1.05 or below. **Bold** is a miss:
above 1.05, and not at or below it when measured again. `?` is unconfirmed: above 1.05 once and at or below it the
second time, which is neither a pass nor a miss. `≈` means that OpenCV's side is the nearest pipeline of several calls,
not one function. **Output** compares whole outputs against a rule per kernel; `—` is a kernel without one. The full
legend, the method and its limits are in the
[root README](https://github.com/yasuomaidana/oxipix#performance-against-opencv), and every cell with both times in
[`main.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/research/opencv-parity/results/gate/main.md).

<!-- opencv-gate:imgproc:begin -->
Measured by [`opencv-gate` run 52914324555](https://github.com/yasuomaidana/oxipix/actions/runs/52914324555) on GitHub-hosted runners, oxipix at commit `49a4b89`. Generated by `comparisons/opencv-gate/table.py` from `docs/research/opencv-parity/results/gate/main.jsonl`; do not edit by hand.

- **Linux arm64**: Neoverse-N2, 4 threads (5 of 5 jobs); OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-31; 5 jobs; load average before measuring 2.0 to 2.5, highest during a cell 3.5.
- **Linux x86_64**: AMD EPYC 7763 64-Core Processor, 4 threads (2 of 5 jobs); AMD EPYC 9V74 80-Core Processor, 4 threads (1 of 5 jobs); INTEL(R) XEON(R) PLATINUM 8573C, 4 threads (1 of 5 jobs); Intel(R) Xeon(R) 6975P-C, 4 threads (1 of 5 jobs); OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-31; 5 jobs; load average before measuring 2.4 to 2.8, highest during a cell 3.2.
- **macOS arm64**: Apple M1 (Virtual), 3 threads (5 of 5 jobs); OpenCV 5.1.0; rustc 1.101.0 (4fe83d837 2026-12-22); measured 2026-12-31; 5 jobs; load average before measuring 3.4 to 4.0, highest during a cell 4.0.

Timed kernels: 113. Pass (at most 1.05 of OpenCV's time) in every cell on every platform: **71**, of which faster than OpenCV in every cell: 61. With at least one miss or error: **37**. Without a miss, and with at least one cell that is unconfirmed or not measured: 5.

| Build | Threads | Timed cells | pass | unconfirmed | miss | error | not measured |
|---|---|---:|---:|---:|---:|---:|---:|
| macOS arm64 | 1 thread | 477 | 462 | 2 | 3 | 0 | 10 |
| macOS arm64 | all threads | 801 | 761 | 13 | 13 | 0 | 14 |
| macOS arm64, no `apple-pool` | 1 thread | 477 | 462 | 2 | 3 | 0 | 10 |
| macOS arm64, no `apple-pool` | all threads | 801 | 754 | 16 | 17 | 0 | 14 |
| Linux arm64 | 1 thread | 477 | 464 | 0 | 3 | 0 | 10 |
| Linux arm64 | all threads | 801 | 785 | 0 | 2 | 0 | 14 |
| Linux x86_64 | 1 thread | 477 | 423 | 0 | 44 | 0 | 10 |
| Linux x86_64 | all threads | 801 | 732 | 0 | 55 | 0 | 14 |

Whole outputs compared (kernel, size and build): 328; 328 pass, 0 miss, 0 error, 0 not measured.

Not measured:

- time, Linux arm64, no result: `match_t40_masked` 256x256, `match_t40_masked` 451x300, `match_t40_masked` 640x480, `match_t40_masked` 1920x1080, `match_t40_masked` 3840x2160, `match_t128_masked` 256x256, `match_t128_masked` 451x300, `match_t128_masked` 640x480, `match_t128_masked` 1920x1080, `match_t128_masked` 3840x2160
- time, Linux x86_64, no result: `match_t40_masked` 256x256, `match_t40_masked` 451x300, `match_t40_masked` 640x480, `match_t40_masked` 1920x1080, `match_t40_masked` 3840x2160, `match_t128_masked` 256x256, `match_t128_masked` 451x300, `match_t128_masked` 640x480, `match_t128_masked` 1920x1080, `match_t128_masked` 3840x2160
- time, macOS arm64, no result: `match_t40_masked` 256x256, `match_t40_masked` 451x300, `match_t40_masked` 640x480, `match_t40_masked` 1920x1080, `match_t40_masked` 3840x2160, `match_t128_masked` 256x256, `match_t128_masked` 451x300, `match_t128_masked` 640x480, `match_t128_masked` 1920x1080, `match_t128_masked` 3840x2160
- time, macOS arm64, no `apple-pool`, no result: `match_t40_masked` 256x256, `match_t40_masked` 451x300, `match_t40_masked` 640x480, `match_t40_masked` 1920x1080, `match_t40_masked` 3840x2160, `match_t128_masked` 256x256, `match_t128_masked` 451x300, `match_t128_masked` 640x480, `match_t128_masked` 1920x1080, `match_t128_masked` 3840x2160
- 18 kernel and size pairs are compared and not timed on purpose: the odd width 1241x1754. They have no row of times.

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
| `page_dhash` ≈ | 3 | 0.08 | 0.08 | 0.08 | 0.08 | 0.11 | 0.11 | 0.13 | 0.13 | faster | pass |
| `page_gray` | 3 | 0.88 | **1.42** | 0.88 | **1.29** | 0.81 | 0.84 | 0.71 | 0.75 | miss 6, unconfirmed 2 of 36 cells | pass |
| `page_hough` | 3 | 0.48 | 0.50 | 0.44 | 0.63 | 0.76 | 0.79 | 0.57 | 0.48 | faster | pass |
| `page_laplacian` | 3 | 0.60 | 0.83 | 0.61 | 0.83 | 0.44 | 0.51 | **1.42** | **1.46** | miss 6 of 36 cells | pass |
| `page_measures` | 3 | 1.02 | 0.996 | 1.05 | 1.05 | 0.53 | 0.53 | 0.54 | 0.55 | parity | pass |
| `page_median3` | 3 | 1.02 | **1.23** | 1.04 | **1.09** | 0.92 | 0.90 | 0.75 | 0.36 | miss 4, unconfirmed 5 of 36 cells | pass |
| `page_open1` | 3 | 0.75 | 0.32 | 0.79 | 0.40 | 0.77 | 0.07 | 1.02 | 0.09 | parity | pass |
| `page_otsu` | 3 | 0.78 | 0.79 | 0.79 | 0.79 | 0.996 | 1.04 | 0.88 | 0.94 | parity | pass |
| `page_otsu_level` | 3 | 0.77 | 0.85 | 0.76 | 0.85 | 0.998 | 0.998 | 0.87 | 0.88 | faster | pass |
| `page_phash` ≈ | 3 | 0.36 | 0.28 | 0.38 | 0.30 | 0.43 | 0.31 | 0.51 | 0.51 | faster | pass |
| `page_resize_1_2` | 3 | 0.92 | 1.08 ? | 0.92 | **1.12** | 0.92 | 0.93 | 0.77 | 0.81 | miss 1, unconfirmed 2 of 36 cells | pass |
| `page_resize_2_1` | 2 | 0.63 | 0.81 | 0.60 | 0.98 | 0.83 | 0.94 | 0.77 | 0.76 | faster | pass ‡ |
| `page_resize_3_2` | 2 | 1.02 | 0.99 | 1.01 | 1.01 | 0.79 | 0.90 | 0.71 | 0.75 | parity | pass |
| `page_skew` | 3 | 0.60 | 0.79 | 0.60 | 0.89 | 0.75 | 0.78 | 0.87 | 0.95 | faster | pass |
| `page_undistort` | 3 | 0.86 | 0.39 | 0.90 | 0.39 | **1.06** | 0.57 | **1.53** | 0.68 | miss 4 of 36 cells | pass |
| `page_unsharp` ≈ | 3 | 0.47 | 0.38 | 0.47 | 0.43 | 0.24 | 0.18 | 0.28 | 0.22 | faster | pass |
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
<!-- opencv-gate:imgproc:end -->

The kernel names are those of the harness: [`cells.py`](https://github.com/yasuomaidana/oxipix/blob/main/comparisons/opencv-gate/cells.py) lists them with their
sizes. **Not measured** by this workflow: `quality::psnr`, `gradient::laplacian`, and ORB, BRIEF and matching on
their own.

Licensed under MIT OR Apache-2.0, at your option.

### Third-party data

The ORB sampling pattern and the sample pictures of the ORB tests come from OpenCV 5.1.0 (Apache-2.0); see
[`NOTICE`](https://github.com/yasuomaidana/oxipix/blob/main/crates/oxipix-imgproc/NOTICE).
