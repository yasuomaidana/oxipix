# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

## [0.3.1] - 2026-12-31

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.3.0] - 2026-12-31

### Added

- `Sobel` chain operation (with `imgproc`): `scale_abs` or `normalize_abs` of `gradient::sobel_x` or `sobel_y` on a
  resident grey picture, byte-equal to the CPU twin. The signed 16-bit response is not kept on the device (OXI-222).
- `Filter2d` chain operation (with `imgproc`): `filter2d::filter2d` of resident grey and RGBA pictures for kernels with
  an integer form (`IntegerKernel`), byte-equal to the CPU twin (OXI-182).
- `Resize` chain operation (with `imgproc`): `INTER_LINEAR` of OpenCV's generic code on resident grey and RGBA
  pictures, byte-equal to `resize` with `ResizeCompat::Portable` (OXI-187).
- `Clahe` chain operation (with `imgproc`): contrast limited adaptive histogram equalisation of a resident grey
  picture; histograms, tables and blend on the device, byte-equal to `clahe::clahe` on Metal (OXI-221).
- `EqualizeHist` chain operation (with `imgproc`): histogram, table and lookup on the device, so a grey picture stays
  resident; byte-equal to `equalize::equalize_hist` (OXI-180).
- `Threshold` chain operation (with `imgproc`): `THRESH_BINARY` of a resident grey picture with a fixed level or with
  Otsu's level, which is found on the device (per-workgroup histograms, one invocation for the search) and never read
  back; equal to the CPU twin `threshold_binary(otsu_level(x))` (OXI-181).
- `GaussianBlur` chain operation (with `imgproc`): Gaussian blur of resident grey and RGBA pictures with a radius of
  at most 32, byte-equal to the CPU twin (OXI-172).
- `Canny` chain operation (with `imgproc`): Canny edges of a resident grey picture, hysteresis included, byte-equal to
  the CPU `canny_from_gradients` of the Sobel responses; after `GaussianBlur::new(1.4)` it is `canny::canny`
  (OXI-169).
- `hough_lines` and `hough_lines_async` (with `imgproc`): the standard line transform of a resident grey edge picture,
  votes and peaks on the device and only the lines read back; bit-equal to `hough::hough_lines`, in the same order
  (OXI-164).
- `hough_circles` and `hough_circles_async` (with `imgproc`): the circle transform of a resident grey picture; edges,
  gradient directions, votes, candidate centres and their radii on the device, and only the candidates read back; equal
  to `hough::hough_circles`, in the same order (OXI-179).
- `Laplacian` chain operation (with `imgproc`): `normalize_abs` or `scale_abs` of `gradient::laplacian` on a resident
  grey picture, byte-equal to the CPU twin (OXI-174).
- `Erode` and `Dilate` chain operations (with `imgproc`): rectangular morphology on resident grey pictures, byte-equal
  to the CPU twins (OXI-162).
- `TopHat`, `BlackHat` and `Gradient` chain operations (with `imgproc`): three passes in one submission, byte-equal
  to the CPU twins (OXI-168).
- `WarpAffine` chain operation (with `imgproc`): bilinear affine warp of resident RGBA pictures, byte-equal to
  `imgproc::warp::warp_affine` on Metal (OXI-165).
- `WarpHomography` chain operation (with `imgproc`): bilinear perspective warp of resident RGBA pictures, byte-equal
  to `imgproc::warp::warp_perspective` on Metal (OXI-170). `WarpPerspective` is unchanged.
- `Remap` chain operation (with `imgproc`): bilinear remap of resident RGBA pictures by a map of source positions,
  byte-equal to `imgproc::warp::remap` on Metal. `GpuChain` now reports a table over the binding limit as
  `GpuError::TooLarge` (OXI-176).
- `InRangeHsv` chain operation (with `imgproc`): the HSV range test of an RGBA picture into a grey mask, byte-equal to
  `oxipix_imgproc::threshold::in_range_hsv` (OXI-167).
- `ssim` and `ssim_async` (with `imgproc`): `quality::ssim` of two resident grey pictures, within 1e-4 of the CPU.
  Nothing but block sums is read back (OXI-171).
- `DistanceColumns`, `DistanceRows`, `GpuChain::then_distance_transform` and `distance_values` (with `imgproc`,
  OXI-160): the exact Euclidean distance transform of a resident grey mask, equal to the CPU bit for bit, for sides
  up to 46340 pixels. No jump flooding, which is approximate. The result holds one `f32` in the four bytes of a pixel.
- `MedianBlur3x3` and `MedianBlur5x5` chain operations (with `imgproc`): per-channel medians of resident grey or RGBA
  pictures, byte-equal to `imgproc::median::median_blur` (OXI-158).

### Changed

- **Breaking:** `GpuError` and `OrbGpuError` are `#[non_exhaustive]`, so later kinds of errors break no caller. A `match` outside the
  crate needs a `_` arm (OXI-231).
- `hough_lines` follows the votes of `hough::hough_lines`, which are now those of OpenCV 5.1.0. The device adds 64-bit
  whole numbers, so nothing depends on how a driver rounds (OXI-219).
- `hough_lines` and `hough_lines_async` order lines with equal votes by `theta` and then by `rho`, as the CPU twin now
  does and as OpenCV does (OXI-212).
- `imgproc` no longer brings the FFT packages of `oxipix-imgproc`; `match_template` here never used them. If you call
  the CPU `oxipix_imgproc::template::match_template` too, turn on the feature `fft` of `oxipix-imgproc` (OXI-216).

## [0.2.1] - 2026-12-15

### Added

- `ResizeExact` chain operation (with `imgproc`): `INTER_LINEAR_EXACT` on resident grey pictures, byte-equal to the
  CPU twin (OXI-151).
- `orb::detect_and_compute` (with `imgproc`): ORB on a resident grey picture, keypoints and descriptors equal to
  `oxipix_imgproc::orb`. One upload and two small readbacks (the corners, then the descriptors) (OXI-155).

## [0.2.0] - 2026-12-14

### Added

- `oxipix-gpu` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
- Resident images (OXI-113): `GpuImage` with `GpuContext::upload` and `create_image`, `download` and
  `download_async`, for `Luma<u8>` (four pixels per `u32`, rows padded to a word) and `Rgba<u8>`.
- `GpuContext::new_async`; `new` now blocks on it.
- Chains (OXI-114): `GpuContext::chain` returns a `GpuChain` that runs `GpuOp`s on a `GpuImage` in one submission,
  with `run` and `run_keep_all`. Operations: `Convolve3x3`, `WarpPerspective` and, with `imgproc`, `Undistort`, each
  with a CPU twin (`GpuOp::run_cpu`).
- `GpuError::ForeignImage` and `GpuError::UnsupportedChannels`.
- A per-context buffer pool keyed by size and usage, with `GpuContext::pool_stats` and `clear_pool`.

### Changed

- **Breaking:** the hidden experimental `GpuContext::chain(rgba, width, height, ops)` and `ChainOp` are gone. Upload
  the picture, build `ctx.chain().then(...)`, `run` it and `download` the result.
- **Breaking:** `GpuError` has two new variants, so an exhaustive `match` needs new arms.
- The crate builds for `wasm32`: there `GpuContext::global` returns `None` (so `GpuImageExt` uses the CPU),
  `new` and `GpuImage::download` do not exist, and the slice-based round-trip methods return an error.

### Fixed

- Pictures too wide or tall to dispatch, and destination sizes that overflowed the byte count, are now
  `GpuError::TooLarge` instead of a panic.
