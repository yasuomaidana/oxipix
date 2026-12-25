# opencv-gate

The harness of the `opencv-gate` workflow. How to start it: [../README.md](../README.md).

- `cpp/` and `src/` are the two sides: same kernel names, parameters and input bytes. `cells.py` lists the cells.
- Modes: `one` (one thread each, CPU time), `all` (all threads, wall clock), `direct` (oxipix called outside a
  rayon pool), `spaced` and `spacedall` (calls 2 ms apart, median and remap).
- A cell is the lower quartile of interleaved rounds. Cells above 1.05 are run a second time in the same job.
- The harness always comes from the branch the workflow runs on; only the library comes from the measured ref.
  Each kernel family is a cargo feature: a family that does not compile against the ref shows as `n/a`.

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
