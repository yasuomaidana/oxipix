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

The comparison decided in [ADR-0003](adr/0003-opencv-comparison-in-its-own-workspace.md) runs from a separate
workspace, `comparisons/opencv` of [rust-cv-guide](https://github.com/yasuomaidana/rust-cv-guide), so libopencv and
libclang never touch this repository. The tables in the README come from its `catalog/benchmarks.json` of 2026-12-05
(Apple M3, OpenCV 5.1.0, oxipix `fdb620e`, whose files are identical to `95f1727`). The load average rose from 4 to 19
during the run, so they are **indicative**, not release-gate results. That catalog and its source pin were not yet
committed to the rust-cv-guide repository when the tables were written.

To reproduce (needs `brew install opencv` and LLVM; see the harness README):

```bash
git clone https://github.com/yasuomaidana/rust-cv-guide
cd rust-cv-guide/comparisons/opencv
# In Cargo.toml set the `rev` of the `oxipix_next` dependency to the oxipix commit to measure.
uptime        # use a quiet machine
./run.sh      # writes ../../catalog/benchmarks.json
```

| README column | Catalog field |
|---|---|
| 1 thread, oxipix | `oxipix_next_ms`: one-thread rayon pool, default release profile |
| 1 thread, OpenCV | `opencv_fresh_ms`: `cv::setNumThreads(1)`, output released before each call |
| All threads, oxipix | `oxipix_next_mt_ms`: default rayon pool, `parallel` on |
| All threads, OpenCV | `opencv_mt_ms`: default threads, output buffer **reused** |
| Size sweep | the same fields of `size_sweep`: 640x480, 1920x1080, 3840x2160 |

The catalog's `parity` field is folded over every backend of a row, so the README applies the same digest rule
(size and mean within 2 grey levels or 5 %, counts within 25 %, match counts within 35 %) to oxipix and OpenCV alone.
Some input labels in the catalog say 640x480 for the 868x600 `building.jpg`; the README gives the real size.

These timings do not follow every rule of section 2 (the parity check is coarse and conversion cost is not shown).
The stricter release gate proposed in [ADR-0006](adr/0006-adoption-gate.md) is `./run.sh gate`, which at the time of
writing is in rust-cv-guide pull request 74, not on its `main`.
