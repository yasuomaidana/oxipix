# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Changed

- `stitch_panorama` registers photos of pages of text: ORB keypoints spread over the frame propose the maps, and block
  correlation refines them. Frames turned against each other, unevenly lit or full of repeated letters now stitch. A
  map is taken only when a survey of the shared part finds no print that contradicts it, seen from either frame, and
  when that part is large enough; a single changed digit or very faint print is often missed; an offset that is not
  the only good one is an error instead of a wrong panorama ([#96](https://github.com/yasuomaidana/oxipix/issues/96),
  OXI-193). The API is unchanged; results differ by parts of a pixel, some pairs with less than a fifth in common are
  now refused, and the error texts gain "look the same at more than one offset".
- `stitch_panorama` keeps every pixel that a frame covers: the outermost rows and columns came out white when a frame's
  shorter side was 2048 pixels or more, or when its map was off by a fraction of a pixel (OXI-193).
- **Breaking with `default-features = false`:** `estimate_orthogonal_drift_ecc` is behind the new feature `fft`, which
  is on by default; add `"fft"` to your features to keep it. Nothing changes with default features (OXI-216).

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-mosaic` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
