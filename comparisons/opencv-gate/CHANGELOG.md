# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The OpenCV gate: ratio table per platform, optional before/after against the merge base.
- `page_*` cells: document pages and 12 MP photos, and a comparison of the whole outputs with a rule per kernel;
  `selfcheck.py` checks that every rule notices a wrong output. Labels and contour points are compared one by one, every
  output in each threading mode, and pixel kernels also at an odd width.
- `gaussian25_rgb`: a Gaussian window of 11 taps, the first cell above 9 taps.
- `*_into` cells: the three Gaussian cells, a window of 11 taps and a warp followed by a blur, with the output pictures
  kept from call to call on both sides (`gaussian_blur_into`, `gaussian_blur_radius_into` and `warp_affine_into`
  against `cv::GaussianBlur` and `cv::warpAffine` into kept `cv::Mat`s). The oxipix side stops if the kept picture is
  not the one the allocating form returns.
- Totals of what passed, missed, failed or was not measured, out of what the request should have measured.
- `table.py`: stores a whole run (the times and the output comparison of every cell) as
  `docs/research/opencv-parity/results/gate/main.jsonl` and generates the tables of the READMEs from it: one row per
  kernel for the whole library and for each crate, and every cell with both times. The states of the cells come from
  `tally.py`, as in the report of a run. `--check` fails when a table differs from the stored results, and `--compare`
  when the stored results and the report of the same run disagree on a cell.
- Tests of the report, the states and the table code in `tests/`, run by CI.

### Changed

- A cell above 1.05 whose re-run is at or below 1.05 is "unconfirmed": not a pass and not a miss, counted in its own
  column and shown with `?`. It was a pass. A cell whose re-run is missing or failed stays a miss. The ratio is taken
  from the two unrounded times, and a ratio is never printed on the other side of 1.0 or 1.05.

### Fixed

- A kernel added to `cells.py` after the stored run no longer fails `table.py --check`. `main.jsonl` records the kernels
  that the measured commit listed (`listed_kernels`), and only those are judged; `table.py` names the later ones.
- The `fft` feature of the harness also turns on `oxipix-mosaic/fft`. Since the FFT became optional, the cropping,
  registration, stitching and panorama cells did not compile against `main` and read as "the ref lacks the API".
  `selfcheck.py` now checks that a harness feature reaches every oxipix crate that has it, and `env.txt` gives the
  compiler's first error for a kernel family that is left out.
- A slow cell whose two sides did different work is "not measured", as a fast one already was, not a miss.
- `run.sh` writes the processor, the day and the shard to `env.txt` (the lines of #104).
- A ratio that rounds to 1.05 from above is printed with more decimals, and a cell whose OpenCV time is zero no longer
  stops the summary.
