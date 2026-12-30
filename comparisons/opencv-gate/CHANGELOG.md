# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The OpenCV gate: ratio table per platform, optional before/after against the merge base.
- `verdict.py`: one function for the ratio, the printed number and the verdict of a cell, used by `report.py` and
  `table.py`.
- `table.py`: stores a run as `docs/research/opencv-parity/results/gate/main.jsonl`, generates the tables of the
  READMEs from it, and `--check` fails when a table differs from the stored results.
- Tests of the report, verdict and table code in `tests/`, run by CI.
- `run.sh` writes the processor, the day and the shard to `env.txt`.

### Fixed

- A cell above 1.05 whose re-run is missing (a job that stops before its re-runs) was read as a pass; it is now marked.
- A ratio that rounds to 1.05 or to 1.00 from the other side is printed with more decimals.
- The summary counts the rows that were above 1.05 only in the first run, and the rows with an empty cell.
- A cell whose OpenCV time is zero no longer stops the summary.
- `page_*` cells: document pages and 12 MP photos, and a comparison of the whole outputs with a rule per kernel;
  `selfcheck.py` checks that every rule notices a wrong output. Labels and contour points are compared one by one, every
  output in each threading mode, and pixel kernels also at an odd width.
- `gaussian25_rgb`: a Gaussian window of 11 taps, the first cell above 9 taps.
- `*_into` cells: the three Gaussian cells, a window of 11 taps and a warp followed by a blur, with the output pictures
  kept from call to call on both sides (`gaussian_blur_into`, `gaussian_blur_radius_into` and `warp_affine_into`
  against `cv::GaussianBlur` and `cv::warpAffine` into kept `cv::Mat`s). The oxipix side stops if the kept picture is
  not the one the allocating form returns.
- Totals of what passed, missed, failed or was not measured, out of what the request should have measured.

### Changed

- A cell above 1.05 whose re-run is at or below 1.05 is "unconfirmed": not a pass and not a miss, counted in its own
  column and shown with `?`. It was a pass. A cell whose re-run is missing or failed stays a miss. The ratio is taken
  from the two unrounded times, and a ratio is never printed on the other side of 1.0 or 1.05.

### Fixed

- The `fft` feature of the harness also turns on `oxipix-mosaic/fft`. Since the FFT became optional, the cropping,
  registration, stitching and panorama cells did not compile against `main` and read as "the ref lacks the API".
  `selfcheck.py` now checks that a harness feature reaches every oxipix crate that has it, and `env.txt` gives the
  compiler's first error for a kernel family that is left out.
- A slow cell whose two sides did different work is "not measured", as a fast one already was, not a miss.
- `run.sh` writes the processor, the day and the shard to `env.txt` (the lines of #104).
- A ratio that rounds to 1.05 from above is printed with more decimals, and a cell whose OpenCV time is zero no longer
  stops the summary.
