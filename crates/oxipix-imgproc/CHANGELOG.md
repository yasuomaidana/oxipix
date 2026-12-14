# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Added

- `oxipix-imgproc` split out of the `oxipix` crate (OXI-116). Not yet published. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
- `pyramid::pyr_up` and `pyr_up_into`: double both sides with a binomial blur, bit-exact with `cv::pyrUp` (default
  arguments) for 1 to 4 channels, multithreaded with `parallel` (OXI-142).
  Explicit SIMD is AVX2 only: there is no NEON kernel, so aarch64 uses autovectorised scalar code and the speed
  claim is AVX2-only.

### Changed

- `pyramid::pyr_down` mirrors the border (`BORDER_REFLECT_101`) instead of replicating it, and is now bit-exact with
  `cv::pyrDown` (default arguments). Results change near the border only (OXI-130).
