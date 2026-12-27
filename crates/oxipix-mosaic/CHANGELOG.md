# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Added

- `map_rgb_planes`: `map_rgb_channels` for a closure that works on `GrayImage`s, without a copy per plane (OXI-210).

### Performance

- `map_rgb_channels` and `map_rgba_channels` take the planes apart in one pass over the picture and put them back in one,
  with AVX2 where the CPU has it and on threads with `parallel`, instead of two passes per channel. All planes are in
  memory at once while they are put back. Every output byte is unchanged (OXI-210).

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-mosaic` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
