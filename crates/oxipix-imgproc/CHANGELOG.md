# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Added

- `imgproc::resize::{resize, resize_into}` with `ResizeCompat::{Portable, KleidiCv}` (OXI-145): `cv::resize` with
  `INTER_LINEAR` on 8-bit pictures of 1 to 4 channels, byte-identical to OpenCV 5.1.0 in two modes. `Portable` is
  OpenCV's own generic code (what x86_64 and plain builds produce); `KleidiCv` is Homebrew OpenCV on Apple silicon
  with its default threads (KleidiCV, then Carotene, then the generic code for the sizes they decline). NEON on
  aarch64 and AVX2 (run-time detected) on x86_64; threaded with the `parallel` feature.
- `apple-pool` feature (on by default, effective only on Apple targets with `parallel`): the Apple worker pool is
  optional. Without it the pool, its `unsafe` code and `Box::leak` are not compiled and bands use the portable path
  (ADR-0006 unsafe containment) (OXI-130).
- `oxipix-imgproc` split out of the `oxipix` crate (OXI-116). Not yet published. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
