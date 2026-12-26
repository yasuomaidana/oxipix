# opencv-gate

The harness of the `opencv-gate` workflow. How to start it: [../README.md](../README.md).

- `cpp/` and `src/` are the two sides: same kernel names, parameters and input bytes. `cells.py` lists the cells.
- Modes: `one` (one thread each, CPU time), `all` (all threads, wall clock), `direct` (oxipix called outside a
  rayon pool), `spaced` and `spacedall` (calls 2 ms apart, median and remap).
- A cell is the lower quartile of interleaved rounds (each round is the median of up to 30 samples of one process).
  Cells above 1.05 are run a second time in the same job.
- Both sides read the same input bytes and allocate a fresh output on every call.
- The harness always comes from the branch the workflow runs on; only the library comes from the measured ref.
  Each kernel family is a cargo feature: a family that does not compile against the ref shows as `n/a`.

## Verdicts

`verdict.py` is the only code that turns two times into a ratio, a printed number and a verdict; `report.py` (the
summary of a run) and `table.py` (the tables of the READMEs) both call it. It works on the unrounded times.

| Verdict | Rule |
|---|---|
| `faster` | ratio below 1.0 |
| `parity` | ratio from 1.0 to 1.05, both included |
| `slower` | ratio above 1.05, and the re-run is not at or below 1.05 (a missing re-run does not clear the cell) |
| `unconfirmed` | above 1.05 in the first run, at or below it in the re-run: neither a pass nor a failure |
| `mismatch` | the output fingerprints differ, so the two sides did different work |
| `n/a`, `error`, `missing` | the ref lacks the API; a side failed; the cell has no row |

Only cells above 1.05 are run again, so taking the better of the two readings would favour a pass: that is why such
a cell is `unconfirmed` and is counted apart. The summary of a run marks (❗) the `slower` cells and gives the number
of rows that were above 1.05 only in the first run. A ratio is printed with two decimals, or with more when two
would put it on the other side of 1.0 or 1.05 (1.0504 is not printed as 1.05). A group of cells has the worst verdict
of its cells.

The fingerprint is coarse: the same size and a mean within 2 grey levels or 5 %, or a count within 25 %. It catches
different work, not a different pixel.

## The tables of the READMEs

```sh
gh run download <run id> -D /tmp/gate                    # the artifacts of a whole run of one commit
python3 -B table.py --collect /tmp/gate --run <run id>   # writes docs/research/opencv-parity/results/gate/main.jsonl
python3 -B table.py                                      # rewrites the marked blocks from that file
python3 -B table.py --check                              # what CI runs: exit 1 when a block differs
python3 -B -m unittest discover -s tests                 # the tests of verdict.py, report.py and table.py
```

- `main.jsonl` holds the description of the run (run id, commit, and per platform the processors, OpenCV, rustc and
  day) and one line per cell with the unrounded times of the first run and of the re-run.
- A block is the text between `<!-- opencv-gate:<name>:begin -->` and `<!-- opencv-gate:<name>:end -->`. `summary` has
  the caption, the counts and one row per kernel (the worst ratio over its sizes, per platform, for one thread and for
  all threads, where `all` covers the modes `all`, `direct`, `spaced` and `spacedall`). `cells` has every cell with
  both times. Ratios, verdicts and counts are computed, never typed.
- `--collect` stops when the jobs measured different commits or a shard is absent. A cell that a whole run measures
  and the file lacks reads `missing` and makes its kernel `missing`.
- The run must come from a harness that writes `cpu`, `measured` and `shard` to `env.txt` (this one does); for an
  older run give `--date`, and the caption says that the processor was not recorded.

## Limits

- Refs from before the `crates/oxipix-imgproc` layout do not build.
- Linux uses OpenCV built from source (cached); macOS uses the current Homebrew OpenCV. The version of each is in
  the summary.
- Hosted runners are shared and noisy: trust a mark that repeats, and re-run before drawing conclusions from
  differences of a few percent.
- A repeated mark is not proof. On macOS, two builds of the same median code have read up to ×1.3 apart in both
  runs (`all` and `spaced` modes): check a 🐢 with a second run.
- A measured ref can run arbitrary code on the runner (build scripts). The jobs have a read-only token, but read a
  pull request from a fork before you measure it.
- A full run with `before_after` takes hours of runner time; give `kernels` when you can.

A new kernel needs a line in `cells.py`, a case in `cpp/` and one in `src/cases/` (a new family also needs a feature
in `Cargo.toml`).
