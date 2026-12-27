# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Changed

- **Breaking with `default-features = false`:** `estimate_orthogonal_drift_ecc` is behind the new feature `fft`, which
  is on by default; add `"fft"` to your features to keep it. Nothing changes with default features (OXI-216).
- Faster page functions with unchanged results (OXI-211): `unwarp_quad_rgba` of an upright quadrilateral copies rows,
  `detect_strip_overlap_zmad` ranks the overlaps with integers and computes the exact score only for the best ones,
  and `stitch_pair_vertical`, `stitch_pair_horizontal` and `stitch_frames_feathered` blend only the pixels that two
  sections or frames share. With `parallel` all of them use several threads on large pictures.

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-mosaic` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
