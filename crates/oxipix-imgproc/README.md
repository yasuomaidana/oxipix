# oxipix-imgproc

Pure-Rust OpenCV-style image processing kernels on 8-bit [`image`](https://crates.io/crates/image) buffers: filters,
morphology, detection, colour, geometry, features, Hough and quality metrics. No native toolchain. It covers part of
OpenCV, and speed parity is a goal that is not reached yet. Part of [oxipix](https://github.com/yasuomaidana/oxipix#readme), where it is `oxipix::imgproc`.

Not on crates.io yet. Until the next release use `main` (pin a `rev`), or the facade
[`oxipix`](https://github.com/yasuomaidana/oxipix#install):

```toml
[dependencies]
oxipix-imgproc = { git = "https://github.com/yasuomaidana/oxipix", rev = "95f1727" }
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
processors, the OpenCV version and the day.

How to read the table:

- A ratio is oxipix time divided by OpenCV time, computed from the unrounded times: below 1 oxipix is faster, above 1
  it is slower.
- **1T** is oxipix in a one-thread rayon pool against `cv::setNumThreads(1)`, in process CPU time. **all** is oxipix
  with `parallel` against OpenCV's default threads, in wall-clock time. It covers every way the harness calls a
  kernel with all threads: inside a rayon pool, from outside any pool and, for the median filter and `remap`, with
  calls 2 ms apart.
- Each kernel is measured at several picture sizes between 256x256 and 3840x2160 (column `Sizes`). The table prints
  the **worst** ratio over those sizes. Every cell, with both times, is in
  [`main.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/research/opencv-parity/results/gate/main.md).
- A time is the lower quartile of at least 9 interleaved rounds, and a round is the median of up to 30 samples. Both
  sides read the same input bytes and allocate a fresh output on every call. Image decoding is not timed.
- **Speed (5 %)** takes every cell of the kernel on every platform: `faster` if all are below 1.0, `parity` if all
  are at most 1.05, otherwise the worst verdict with the number of cells that have it. A cell above 1.05 is measured a
  second time. **Bold** means that the second measurement did not bring it to 1.05 or below (`slower`). `?` means that
  it did (`unconfirmed`): such a cell counts neither as within 1.05 nor as above it, because the better of two
  measurements is biased towards a pass.
- `≠` (`mismatch`) means that the output fingerprints of the two sides differ, so they did different work. The
  fingerprint is coarse: the same size and a mean within 2 grey levels or 5 %, or a count within 25 %. It is not
  pixel-for-pixel parity. `n/a` means that the measured commit lacks the operation, and `missing` that a cell has no
  result.
- macOS is measured twice, with the `apple-pool` feature and without it.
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
sizes. **Not measured** by this workflow: `quality::psnr`, `blur::box_blur`, `gradient::laplacian`, BRIEF and
matching, connected components, perceptual hashes and phase correlation.

Licensed under MIT OR Apache-2.0, at your option.

### Third-party data

The ORB sampling pattern and the sample pictures of the ORB tests come from OpenCV 5.1.0 (Apache-2.0); see
[`NOTICE`](https://github.com/yasuomaidana/oxipix/blob/main/crates/oxipix-imgproc/NOTICE).
