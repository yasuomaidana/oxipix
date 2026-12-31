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

> **Indicative numbers, not release-gate results.** Measured 2026-12-05 on one Apple M3 (8 threads, macOS,
> aarch64) against OpenCV 5.1.0 (Homebrew build with the KleidiCV 26.09 and carotene HALs, TBB). The load average was
> 4 at the start of the run and 19 at the end. Nothing here is measured on x86_64.

**Short version: OpenCV is still faster on most of what was measured.** Of 26 rows with comparable timings (the ORB row
is excluded, `find_contours` was not measured), oxipix is within 1.05x of OpenCV or faster on **8 on one thread** and
**7 on all threads**; it is slower on 18 and 19. In the size sweep it is within 1.05x or faster in 7 of 24 cells on one
thread and 4 of 24 on all threads (one `pyrDown` cell of each was not re-timed and is not counted). Some of these rows
are `not checked`. The largest gaps are the median filter (7x to 14x on one or all threads, 27x on the small
photograph), the distance transform (4x), bilateral filtering, erosion, `pyrDown` and, on all threads, the unthreaded
`convert_scale` (5.3x).

Times are median wall-clock milliseconds, without image decoding. `ratio` is oxipix time divided by OpenCV time:
below 1 oxipix is faster, above 1 it is slower. **One thread** is oxipix in a one-thread rayon pool against
`cv::setNumThreads(1)`, both allocating a fresh output on every call. **All threads** is oxipix with `parallel` on the
default rayon pool against OpenCV's default 8 threads; there OpenCV reuses its output buffer and oxipix allocates one.
Kernels without a threaded path, and outputs under 262,144 elements, run on one thread in both columns. The measured
oxipix source is commit `fdb620e`, whose files are identical to `95f1727` on `main`.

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
| `arith::add_weighted` / `addWeighted` | 320x240 RGB | 0.064 | 0.038 | 1.68 | 0.065 | 0.018 | 3.61 | slower: 1T 1.68, all 3.61 | not checked (a) |
| `arith::convert_scale` / `convertTo` | 600x400 RGB | 0.137 | 0.064 | 2.14 | 0.137 | 0.026 | 5.27 | slower: 1T 2.14, all 5.27 | match |
| `quality::psnr` / PSNR | 868x600 grey | 0.022 | 0.146 | 0.15 | 0.022 | 0.089 | 0.25 | faster | not checked (a, b) |
| `quality::ssim` / SSIM, 11x11 | 868x600 grey | 5.763 | 3.097 | 1.86 | 5.557 | 3.038 | 1.83 | slower: 1T 1.86, all 1.83 | not checked (a, b) |
| `features::fast` / `FAST` | 868x600 grey | - | - | <= 1.03 | - | - | <= 1.03 | parity | match (c); indicative, measured under load, not yet on an idle machine (OXI-132) |
| `orb::orb_detect_and_compute` / `ORB` | 868x600 grey | 3.835 | 5.690 | 0.67 | 3.498 | 6.132 | 0.57 | faster | match (d); indicative, measured at a load of 28 |
| FAST + BRIEF + matching / same | 868x600 vs 856x593 grey | 7.433 | 2.369 | 3.14 | 7.189 | 2.308 | 3.11 | slower: 1T 3.14, all 3.11 | match (e) |
| `warp::warp_perspective` / `warpPerspective` | 640x480 RGB | 0.884 | 0.586 | 1.51 | 0.277 | 0.152 | 1.82 | slower: 1T 1.51, all 1.82 | match |
| `otsu_level` + `threshold_binary` / `THRESH_OTSU` | 384x303 grey | 0.036 | 0.030 | 1.20 | 0.037 | 0.032 | 1.16 | slower: 1T 1.20, all 1.16 | match |
| `threshold::in_range_hsv` / `cvtColor` + `inRange` | 320x240 RGB | 0.260 | 0.124 | 2.10 | 0.261 | 0.124 | 2.10 | slower: 1T 2.10, all 2.10 | match |
| `equalize::equalize_hist` / `equalizeHist` | 868x600 grey | 0.319 | 0.254 | 1.26 | 0.320 | 0.567 | 0.56 | slower: 1T 1.26 | match |
| `morph::erode` 5x5 / `erode` | 384x303 grey | 0.038 | 0.010 | 3.80 | 0.038 | 0.010 | 3.80 | slower: 1T 3.80, all 3.80 | match |
| `morph::top_hat` 7x7 / `morphologyEx` | 384x303 grey | 0.070 | 0.028 | 2.50 | 0.070 | 0.028 | 2.50 | slower: 1T 2.50, all 2.50 | match |
| `distance::euclidean` / `distanceTransform` | 384x303 mask | 0.995 | 0.249 | 4.00 | 0.980 | 0.250 | 3.92 | slower: 1T 4.00, all 3.92 | not checked (a, f) |
| `contours::find_contours` / `findContours` | 560x420 mask | not measured | 0.158 | - | not measured | 0.132 | - | - | - |
| `blur::box_blur` 5x5 / `blur` | 451x300 RGB | 0.229 | 0.239 | 0.96 | 0.108 | 0.239 | 0.45 | faster | match |
| `blur::gaussian_blur` 1.1 / `GaussianBlur` | 451x300 RGB | 0.271 | 0.198 | 1.37 | 0.128 | 0.081 | 1.58 | slower: 1T 1.37, all 1.58 | match (g) |
| `median::median_blur` 5x5 / `medianBlur` | 451x300 RGB | 3.221 | 0.435 | 7.40 | 3.228 | 0.118 | 27.36 | slower: 1T 7.40, all 27.36 | match |
| `bilateral::bilateral_filter` d=5 / `bilateralFilter` | 451x300 RGB | 3.416 | 0.806 | 4.24 | 0.854 | 0.437 | 1.95 | slower: 1T 4.24, all 1.95 | match (h) |
| `filter2d::filter2d` 5x5 / `filter2D` | 451x300 RGB | 0.862 | 0.662 | 1.30 | 0.444 | 0.662 | 0.67 | slower: 1T 1.30 | match |
| Gaussian + `gradient::laplacian` / `Laplacian` | 868x600 grey | 0.896 | 0.746 | 1.20 | 0.650 | 0.514 | 1.26 | slower: 1T 1.20, all 1.26 | match (i) |
| `gradient::sobel_x` + `scale_abs` / `Sobel` | 868x600 grey | 0.098 | 0.144 | 0.68 | 0.102 | 0.148 | 0.69 | faster | match |
| `canny::canny` / `GaussianBlur` + `Canny` | 868x600 grey | 1.752 | 2.214 | 0.79 | 1.631 | 0.754 | 2.16 | slower: all 2.16 | match |
| Canny + `hough::hough_lines` / `HoughLines` | 868x600 grey | 5.944 | 6.727 | 0.88 | 5.846 | 2.368 | 2.47 | slower: all 2.47 | match |
| `hough::hough_circles` / `HoughCircles` | 384x303 grey | 0.899 | 3.944 | 0.23 | 0.899 | 1.405 | 0.64 | faster | not checked (a, j) |
| `pyramid::pyr_down` x3 / `pyrDown` | 451x300 RGB | 0.136 | 0.045 | 3.02 | 0.137 | 0.037 | 3.70 | slower: 1T 3.02, all 3.70 | match |
| `warp::warp_affine` / `warpAffine` | 512x512 RGB | 0.632 | 0.264 | 2.39 | 0.203 | 0.075 | 2.71 | slower: 1T 2.39, all 2.71 | match |
| `template::match_template` SSE / `TM_SQDIFF` | 451x300 vs 40x40 grey | 1.061 | 1.635 | 0.65 | 1.058 | 0.878 | 1.21 | slower: all 1.21 | not checked (a) |

Notes:

- (a) No comparable fingerprint on one or both sides.
- (b) The OpenCV side is the PSNR or SSIM formula written with OpenCV primitives, not a dedicated OpenCV function, and
  the second input is blurred by each side's own library. The PSNR figure is not stable: an optimised build of the same
  code (fat LTO, `target-cpu=native`) measured 0.160 ms instead of 0.022 ms.
- (c) The harness flags this row `mismatch` because another library it measures finds fewer corners; oxipix (2097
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
| Gaussian blur 1.1, RGB (g) | 0.586 / 0.435 (1.35) | 3.921 / 2.908 (1.35) | 16.527 / 11.586 (1.43) |
| Sobel x, grey | 0.059 / 0.087 (0.68) | 0.365 / 0.541 (0.67) | 2.019 / 2.266 (0.89) |
| Canny with blur, grey | 1.003 / 1.443 (0.70) | 5.868 / 6.622 (0.89) | 21.297 / 19.122 (1.11) |
| Median 5x5, RGB | 7.113 / 0.925 (7.69) | 47.944 / 5.560 (8.62) | 194.575 / 21.635 (8.99) |
| Erode 5x5, grey | 0.076 / 0.026 (2.92) | 0.457 / 0.168 (2.72) | 2.015 / 0.657 (3.07) |
| Bilateral d=5, RGB (h) | 7.076 / 1.817 (3.89) | 48.512 / 12.405 (3.91) | 188.994 / 50.008 (3.78) |
| Warp affine, RGB | 0.736 / 0.310 (2.37) | 4.926 / 2.009 (2.45) | 20.904 / 8.879 (2.35) |
| pyrDown, RGB (k) | not re-timed | (0.72) | (0.70) |

### Size sweep, all threads (ms)

| Operation | 640x480: oxipix / OpenCV (ratio) | 1920x1080 | 3840x2160 |
|---|---:|---:|---:|
| Gaussian blur 1.1, RGB (g) | 0.233 / 0.162 (1.44) | 1.098 / 0.813 (1.35) | 3.870 / 3.054 (1.27) |
| Sobel x, grey | 0.059 / 0.087 (0.68) | 0.380 / 0.389 (0.98) | 2.069 / 1.658 (1.25) |
| Canny with blur, grey | 0.981 / 0.457 (2.15) | 4.991 / 1.784 (2.80) | 17.455 / 4.929 (3.54) |
| Median 5x5, RGB | 2.431 / 0.218 (11.15) | 14.792 / 1.312 (11.27) | 61.534 / 4.536 (13.57) |
| Erode 5x5, grey | 0.078 / 0.026 (3.00) | 0.457 / 0.168 (2.72) | 2.004 / 0.663 (3.02) |
| Bilateral d=5, RGB (h) | 1.593 / 0.669 (2.38) | 11.968 / 3.188 (3.75) | 42.716 / 11.134 (3.84) |
| Warp affine, RGB | 0.229 / 0.086 (2.66) | 1.176 / 0.469 (2.51) | 4.783 / 2.196 (2.18) |
| pyrDown, RGB (k) | not re-timed | (0.65) | (0.68) |

The sweep scales two photographs to each size; the two sides use their own resize filters. Notes (g) and (h) apply.
(k) `pyr_down` row: ratios only, from the OXI-130 gate run (`bench/opencv-gate` harness, Apple M3, lower quartile of 9 interleaved rounds, 1080p and 4K, 3 channels, OpenCV 5.1.0; **indicative**: the machine load was 12 to 35, above the ADR-0006 limit of 10). The all-thread ratios use the work-stealing pool with 32 KB stripes. The same run gives r from 0.37 to 1.00 for 1 and 4 channels at every size (1 channel all-thread: 0.66 at 1080p, 0.68 at 4K); the rayon fallback without `apple-pool` misses at 1 channel (1.13 at 1080p). It is bit-exact with `cv::pyrDown`; the milliseconds and the 640x480 column were not re-timed, and the 451x300 row above predates it.
All sweep rows pass the output fingerprint check.

Operations of this crate that have no row here are **not measured** against OpenCV, among them
`find_contours`, `approx_poly_dp`, CLAHE, sharpening, `undistort`, `remap`, connected components, perceptual hashes,
phase correlation, dilation and the other compound morphology.

The harness is `comparisons/opencv` in [rust-cv-guide](https://github.com/yasuomaidana/rust-cv-guide); how to
reproduce is in [`docs/04_BENCHMARK_METHODOLOGY.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/04_BENCHMARK_METHODOLOGY.md).


Licensed under MIT OR Apache-2.0, at your option.

### Third-party data

The ORB sampling pattern and the sample pictures of the ORB tests come from OpenCV 5.1.0 (Apache-2.0); see
[`NOTICE`](https://github.com/yasuomaidana/oxipix/blob/main/crates/oxipix-imgproc/NOTICE).
