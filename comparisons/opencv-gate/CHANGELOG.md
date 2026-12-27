# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The OpenCV gate: ratio table per platform, optional before/after against the merge base.
- `page_*` cells: document pages and 12 MP photos, and a comparison of the whole outputs with a rule per kernel;
  `selfcheck.py` checks that every rule notices a wrong output. Labels and contour points are compared one by one, every
  output in each threading mode, and pixel kernels also at an odd width.
- Totals of what passed, missed, failed or was not measured, out of what the request should have measured.

### Fixed

- The `fft` feature of the harness also turns on `oxipix-mosaic/fft`. Since the FFT became optional, the cropping,
  registration, stitching and panorama cells did not compile against `main` and read as "the ref lacks the API".
  `selfcheck.py` now checks that a harness feature reaches every oxipix crate that has it, and `env.txt` gives the
  compiler's first error for a kernel family that is left out.
- A slow cell whose two sides did different work is "not measured", as a fast one already was, not a miss.
- `run.sh` writes the processor, the day and the shard to `env.txt` (the lines of #104).
- A ratio that rounds to 1.05 from above is printed with more decimals, and a cell whose OpenCV time is zero no longer
  stops the summary.
