# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The OpenCV gate: ratio table per platform, optional before/after against the merge base.
- `page_*` cells: document pages and 12 MP photos, and a comparison of the whole outputs with a rule per kernel;
  `selfcheck.py` checks that every rule notices a wrong output. Labels and contour points are compared one by one, every
  output in each threading mode, and pixel kernels also at an odd width.
- `page_hough_fine`: `hough_lines_with` in steps of a tenth of a degree on the edges of text.
- Totals of what passed, missed, failed or was not measured, out of what the request should have measured.
