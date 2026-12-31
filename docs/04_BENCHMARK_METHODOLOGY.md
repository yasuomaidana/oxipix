# 04 — Benchmark methodology

Performance claims in the README and the documentation site must be reproducible from a command in this file. A number
that cannot be reproduced does not go in the documentation.

## 1. What is measured today

`benches/gpu_vs_cpu.rs` (criterion, release profile) on a **1600 x 1200 RGBA** image (1.92 MP) generated in memory.
Every GPU figure **includes upload and readback**, because that is what a caller pays.

```bash
cargo bench --features gpu --bench gpu_vs_cpu
```

Result of the run recorded on 2026-11-24 (Apple M3, wgpu 30, Metal; criterion median of 100 samples):

| Benchmark | What it runs | Median |
|---|---|---|
| `oxipix_gpu_filter3x3_2MP` | `gpu_filter3x3` with a box kernel, on the GPU | 4.2 ms |
| `oxipix_cpu_filter3x3_2MP` | `gpu::cpu::convolve3x3`, the single-threaded reference | 25.8 ms |
| `imageproc_filter3x3_2MP_baseline` | `imageproc::filter::filter3x3` on **RGB** (3 channels, no alpha) | 15.1 ms |
| `oxipix_gpu_warp_2MP` | `gpu_warp_perspective`, 1600 x 1200 output | 4.7 ms |
| `oxipix_cpu_warp_2MP` | `gpu::cpu::warp_perspective`, the single-threaded reference | 19.9 ms |

Reading the table:

- The GPU path is about 3.6x faster than `imageproc` and 6x faster than oxipix's own CPU reference for the 3x3 filter,
  and about 4x faster than the CPU reference for the warp, **at this image size on this machine**.
- The CPU reference is a specification (it defines what the shaders must produce), not an optimised kernel. The fair CPU
  comparison for the filter is `imageproc`, and note that it processes 3 channels where oxipix processes 4.
- Small images are faster on the CPU because of transfer overhead. Measure at your own sizes before enabling `gpu`.
- Repeated runs on the same machine vary by several percent; an earlier run recorded 3.8 / 27 / 21 / 3.6 / 21 ms.

## 2. Rules for any comparison

1. **Check parity before timing.** Two implementations are only compared once their outputs agree within a stated
   tolerance (maximum absolute channel difference, PSNR, or IoU for shapes). Different borders, interpolation or
   rounding make a comparison meaningless.
2. **Report conversion cost separately.** Moving an `image::RgbaImage` into another library's container (for example
   an OpenCV `Mat`, with its BGR channel order) is part of the wrapper's cost to the caller but not of its kernel. Both
   numbers are shown.
3. **Same work.** Same input, same output size, same channel count, same interpolation. When a library cannot do the
   same work (for example no alpha), say so next to the number.
4. **Record the environment.** CPU, GPU, OS, rustc, crate versions, and for OpenCV its version and build flags.
5. **Warm and steady.** Criterion warm-up and at least 100 samples; GPU benchmarks use the shared context so pipeline
   compilation is excluded.
6. **Report losses.** Cases where another library is faster are published with the same prominence.

## 3. Comparison with OpenCV

The tables of the READMEs come from the `opencv-gate` workflow (`comparisons/opencv-gate`, usage in
[`comparisons/README.md`](../comparisons/README.md)), which builds OpenCV and oxipix on GitHub-hosted runners (macOS
arm64, Linux arm64, Linux x86_64) and measures every cell of `cells.py`.

| Step | Where | What a person does |
|---|---|---|
| Measure | `gh workflow run opencv-gate.yml --ref main -f ref=<commit of main>` | starts the run: every kernel, no `before_after` |
| Store | `table.py --collect <artifacts> --run <id>` writes `docs/research/opencv-parity/results/gate/main.jsonl` | downloads the artifacts and commits the file |
| Check | `table.py --compare <artifacts>/ratio-table/table.md` | nothing: it fails when the stored file and the report of the run disagree on a cell |
| Publish | `table.py` rewrites the marked blocks of `README.md`, `crates/oxipix-imgproc/README.md`, `crates/oxipix-mosaic/README.md` and `results/gate/main.md` | commits the result |
| Guard | `table.py --check` in CI (job `opencv-tables`) | nothing: a hand edit or a stale block fails the job |

No number is copied or computed by hand between the measurement and the README: the stored file holds the unrounded
times of both sides and the output comparison, and the ratio, the printed number, the state of a cell (pass,
unconfirmed, miss, error, not measured) and every count come from `comparisons/opencv-gate/tally.py`, the code that
also judges the report of a run. The rules (statistic, clocks, threads, states, the re-run of cells above 1.05) are
in [`comparisons/opencv-gate/README.md`](../comparisons/opencv-gate/README.md).

What this does not give:

- Only the `page_*` kernels have their whole outputs compared with OpenCV's (column `Output`). For every other kernel
  the fingerprint that guards "same work" is coarse (size and mean, or a count). Section 2, rule 1 asks for more; the
  pixel-level parity of those kernels is checked by their own tests, not by this run.
- Hosted runners are shared machines, and the jobs of one platform can land on different processors. A ratio within a
  few percent of 1.05 can fall on either side from one run to the next.
- The table describes the commit named in its caption. It is not regenerated on every merge; refresh it after a
  change to a measured kernel.

Before 2026-12-26 the READMEs carried a table timed by hand on one Apple M3 with the `comparisons/opencv` harness of
[rust-cv-guide](https://github.com/yasuomaidana/rust-cv-guide). Its oxipix times were never stored anywhere, so it
could not be traced or regenerated, and it was removed.
