# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Added

- `oxipix-imgproc` split out of the `oxipix` crate (OXI-116). Not yet published. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
- `features::fast(image, threshold, non_max_suppression)`: `cv::FAST` (`TYPE_9_16`) exactly (corners, responses
  and order) and threaded with `parallel` (OXI-132). Timings against OpenCV 5.1.0 (at most 1.03x in every measured
  cell) are indicative only, taken under load; the ADR-0006 gate is undecided. Uses the `wide` crate; the portable
  `wide` path has no `unsafe`, which is confined to `detect/simd` (AVX2 and ring loads).

### Changed

- **FAST behaviour** (OXI-132): `Corner::score` is now OpenCV's response (the largest threshold at which the pixel
  is still a corner), not the sum of the ring differences above the threshold, so `strongest` may pick other
  corners. `fast9` also lists corners whose score is 0 (only possible at threshold 0).
- `features::suppress_non_max` keeps a corner only when its score is strictly above all eight neighbours': equal
  neighbours now remove each other (they used to be resolved by position), and score 0 is always dropped.
- `features::brief` is faster; its output is unchanged.

