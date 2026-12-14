# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Added

- `apple-pool` feature (on by default, effective only on Apple targets with `parallel`): the Apple worker pool is
  optional. Without it the pool, its `unsafe` code and `Box::leak` are not compiled and bands use the portable path
  (ADR-0006 unsafe containment) (OXI-130).
- `oxipix-imgproc` split out of the `oxipix` crate (OXI-116). Not yet published. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).

### Changed

- `pyramid::pyr_down` mirrors the border (`BORDER_REFLECT_101`) instead of replicating it, and is now bit-exact with
  `cv::pyrDown` (default arguments). Results change near the border only (OXI-130).
