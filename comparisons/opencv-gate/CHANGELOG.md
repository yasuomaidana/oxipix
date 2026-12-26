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
