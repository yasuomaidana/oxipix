# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Added

- `oxipix-gpu` split out of the `oxipix` crate (OXI-116). Not yet published. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
- Resident images (OXI-113): `GpuImage` with `GpuContext::upload` and `create_image`, `download` and
  `download_async`, for `Luma<u8>` (four pixels per `u32`, rows padded to a word) and `Rgba<u8>`.
- `GpuContext::new_async`; `new` now blocks on it.
- A per-context buffer pool keyed by size and usage, with `GpuContext::pool_stats` and `clear_pool`.

### Changed

- The crate builds for `wasm32`: there `GpuContext::global` returns `None` (so `GpuImageExt` uses the CPU),
  `new` and `GpuImage::download` do not exist, and the slice-based round-trip methods return an error.

### Fixed

- Pictures too wide or tall to dispatch, and destination sizes that overflowed the byte count, are now
  `GpuError::TooLarge` instead of a panic.
