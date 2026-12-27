# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Changed

- **Breaking with `default-features = false`:** `estimate_orthogonal_drift_ecc` is behind the new feature `fft`, which
  is on by default; add `"fft"` to your features to keep it. Nothing changes with default features (OXI-216).
### Added

- `map_rgb_planes`: `map_rgb_channels` for a closure that works on `GrayImage`s, without a copy per plane (OXI-210).

### Performance

- `map_rgb_channels` and `map_rgba_channels` take the planes apart in one pass over the picture and put them back in one,
  with AVX2 where the CPU has it and on threads with `parallel`, instead of two passes per channel. The memory peak is
  during the last call of the closure, when all planes and the result being made are held: four planes for
  `map_rgb_channels`, where it was two. Every output byte is unchanged (OXI-210).

### Changed

- `map_rgb_channels` and `map_rgba_channels` leave the picture unchanged when the closure panics. Before, the channels
  that were already finished had been written (OXI-210).

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-mosaic` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
