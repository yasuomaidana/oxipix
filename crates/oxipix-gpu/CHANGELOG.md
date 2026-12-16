# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Added

- `DistanceColumns`, `DistanceRows`, `GpuChain::then_distance_transform` and `distance_values` (with `imgproc`,
  OXI-160): the exact Euclidean distance transform of a resident grey mask, equal to the CPU bit for bit, for sides
  up to 46340 pixels. No jump flooding, which is approximate. The result holds one `f32` in the four bytes of a pixel.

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
