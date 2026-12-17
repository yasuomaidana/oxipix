# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Changed

- `resize` is faster. `ResizeCompat::Exact` computes the rows first and picks the sources of eight output bytes with
  two table lookups (about four times faster on grey, three on colour); `ResizeCompat::Portable` resamples sixteen
  bytes per step on NEON and blends rows in vector code; the setups of the latest resizes (taps and gather windows)
  are kept; the halving by two works on a whole band; the work runs in 32 KB stripes that the calling thread helps
  with; a grey picture shrunk by two loads even and odd bytes with one de-interleaving load. Every output byte is
  unchanged (OXI-187).
- `blur::gaussian_blur` and `blur::gaussian_blur_radius` with a radius of 1 to 4 (3 to 9 taps) are faster: all taps
  are summed in one pass in 16-bit fixed point and only the rows the vertical pass needs are kept. Every output byte
  is unchanged (OXI-172).
- `canny::canny` and `canny::canny_from_gradients` are faster on one thread, and with `parallel` the gradient,
  non-maximum suppression and hysteresis run on the worker threads. The edge maps are unchanged (OXI-169).
- `hough::hough_lines` is faster on one thread (the votes are counted one angle at a time), and with `parallel` the
  angles are split over the worker threads. The lines and their order are unchanged (OXI-164).
- `gradient::laplacian` sums three rows in one pass instead of building intermediate planes, `gradient::normalize_abs`
  divides in vectorisable `f32`, and both run on row bands with `parallel`. Every output value is unchanged (OXI-174).

## [0.2.1] - 2026-12-15

### Added

- `imgproc::orb` (OXI-153, OXI-154): the ORB detector and descriptor, equal to `cv::ORB` of OpenCV 5.1.0 keypoint for
  keypoint and byte for byte on macOS arm64 and Linux x86_64 and arm64, each against OpenCV built there. Within 1.05
  times the time of `cv::ORB` at 256x256, 1080p and 4K on those platforms. `WTA_K` 3 and 4 are refused.
- `ResizeCompat::Exact` (OXI-151): `cv::resize` with `INTER_LINEAR_EXACT` on 8-bit pictures of 1 to 4 channels,
  byte-exact. `ResizeCompat` is not `#[non_exhaustive]`, so a `match` on it without a wildcard needs a new arm.

## [0.2.0] - 2026-12-14

### Added

- `imgproc::resize::{resize, resize_into}` with `ResizeCompat::{Portable, KleidiCv}` (OXI-145): `cv::resize` with
  `INTER_LINEAR` on 8-bit pictures of 1 to 4 channels, byte-identical to OpenCV 5.1.0 in two modes. `Portable` is
  OpenCV's own generic code (what x86_64 and plain builds produce); `KleidiCv` is Homebrew OpenCV on Apple silicon
  with its default threads (KleidiCV, then Carotene, then the generic code for the sizes they decline). NEON on
  aarch64 and AVX2 (run-time detected) on x86_64; threaded with the `parallel` feature.
- `apple-pool` feature (on by default, effective only on Apple targets with `parallel`): the Apple worker pool is
  optional. Without it the pool, its `unsafe` code and `Box::leak` are not compiled and bands use the portable path
  (ADR-0006 unsafe containment) (OXI-130).
- `oxipix-imgproc` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
- `features::fast(image, threshold, non_max_suppression)`: `cv::FAST` (`TYPE_9_16`) exactly (corners, responses
  and order) and threaded with `parallel` (OXI-132). Timings against OpenCV 5.1.0 (at most 1.03x in every measured
  cell) are indicative only, taken under load; the ADR-0006 gate is undecided. Uses the `wide` crate; the portable
  `wide` path has no `unsafe`, which is confined to `detect/simd` (AVX2 and ring loads).
- `pyramid::pyr_up` and `pyr_up_into`: double both sides with a binomial blur, bit-exact with `cv::pyrUp` (default
  arguments) for 1 to 4 channels, multithreaded with `parallel` (OXI-142).
  Explicit SIMD is AVX2 only: there is no NEON kernel, so aarch64 uses autovectorised scalar code and the speed
  claim is AVX2-only.

### Changed

- **FAST behaviour** (OXI-132): `Corner::score` is now OpenCV's response (the largest threshold at which the pixel
  is still a corner), not the sum of the ring differences above the threshold, so `strongest` may pick other
  corners. `fast9` also lists corners whose score is 0 (only possible at threshold 0).
- `features::suppress_non_max` keeps a corner only when its score is strictly above all eight neighbours': equal
  neighbours now remove each other (they used to be resolved by position), and score 0 is always dropped.
- `features::brief` is faster; its output is unchanged.
- `pyramid::pyr_down` mirrors the border (`BORDER_REFLECT_101`) instead of replicating it, and is now bit-exact with
  `cv::pyrDown` (default arguments). Results change near the border only (OXI-130).

