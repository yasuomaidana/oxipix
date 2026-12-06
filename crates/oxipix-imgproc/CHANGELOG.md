# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Added

- `imgproc::resize::{resize, resize_into}` with `ResizeCompat::{Portable, KleidiCv}` (OXI-145): `cv::resize` with
  `INTER_LINEAR` on 8-bit pictures of 1 to 4 channels, byte-identical to OpenCV 5.1.0 in two modes. `Portable` is
  OpenCV's own generic code (what x86_64 and plain builds produce); `KleidiCv` is Homebrew OpenCV on Apple silicon
  with its default threads (KleidiCV, then Carotene, then the generic code for the sizes they decline). NEON on
  aarch64 and AVX2 (run-time detected) on x86_64; threaded with the `parallel` feature.

- `oxipix-imgproc` split out of the `oxipix` crate (OXI-116). Not yet published. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
- `pyramid::pyr_up` and `pyr_up_into`: double both sides with a binomial blur, bit-exact with `cv::pyrUp` (default
  arguments) for 1 to 4 channels, multithreaded with `parallel` (OXI-142).

### Changed

- `pyramid::pyr_down` mirrors the border (`BORDER_REFLECT_101`) instead of replicating it, and is now bit-exact with
  `cv::pyrDown` (default arguments). Results change near the border only (OXI-130).
- `features::fast(image, threshold, non_max_suppression)`: `cv::FAST` (`TYPE_9_16`) exactly (corners, responses
  and order), at least as fast as OpenCV 5.1.0 on the measured pictures and threaded with `parallel` (OXI-132). Uses
  the `wide` crate; no `unsafe`.

### Changed

- **FAST behaviour** (OXI-132): `Corner::score` is now OpenCV's response (the largest threshold at which the pixel
  is still a corner), not the sum of the ring differences above the threshold, so `strongest` may pick other
  corners. `fast9` also lists corners whose score is 0 (only possible at threshold 0).
- `features::suppress_non_max` keeps a corner only when its score is strictly above all eight neighbours': equal
  neighbours now remove each other (they used to be resolved by position), and score 0 is always dropped.
- `features::brief` is faster; its output is unchanged.

