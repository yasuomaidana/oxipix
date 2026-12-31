# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

## [0.3.1] - 2026-12-31

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.3.0] - 2026-12-31

### Changed

- **The outlines are different, and now those of OpenCV** (OXI-212, issue #4). `trace_moore_neighbor_contours` and
  `vectorize_rgba_to_svg` follow each border once, holes included, from its first point back to it, like `findContours`.
  Before, holes gave small loops inside the ink, borders were followed several times, and a contour ended after 1000
  steps. On a page of text the SVG has about a third of the points.
- `trace_moore_neighbor_contours` also returns contours of one or two points (single cells and pairs), which it left
  out. `vectorize_rgba_to_svg` still leaves out polygons of fewer than three points.
- `vectorize_rgba_to_svg` simplifies closed contours like `approxPolyDP`, which also moves the first point of a path and
  drops the start point where it lies on a straight line.
- `otsu_threshold` counts the grey levels in about half the time; its results are unchanged.
- The crate depends on `oxipix-imgproc` (without default features), whose border following and histogram it uses. That
  adds `wide` and its dependencies to the build, but no FFT crates or threads.

### Added

- `approx_closed_polygon`: `approxPolyDP` for closed contours, point for point.

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-vectorize` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
