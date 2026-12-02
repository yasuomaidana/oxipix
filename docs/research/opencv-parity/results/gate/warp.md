# warp and remap against cv::warpPerspective and cv::remap (OXI-119)

Machine: Apple M3, 8 threads. OpenCV 5.1.0 (Homebrew), default 8 threads or one. 4-channel pictures at 256x256, 1080p
and A4 (2480x3508). Kernel: `imgproc::geometry::bilinear` (plain safe Rust), built with `--features parallel`.
Two sets of nine paired rounds on a quiet machine (1-minute load 5.9 to 3.1, then 3.1 to 4.8), through the benchmark
queue. r = lower quartile of oxipix / lower quartile of OpenCV; single thread is CPU time, all threads is wall time.
The two sets agree to within 0.01 or 0.02.

| size | cell | allocating (set 1 / set 2) | `*_into`, reused output (set 1 / set 2) |
|---|---|---|---|
| 256 | warp 1 thread | 0.83 / 0.83 | 0.82 / 0.82 |
| 256 | warp all | 0.78 / 0.76 | 0.71 / 0.70 |
| 256 | remap 1 thread | 0.92 / 0.92 | 0.91 / 0.91 |
| 256 | remap all | 0.86 / 0.84 | 0.79 / 0.77 |
| 1080p | warp 1 thread | 0.80 / 0.79 | 0.79 / 0.78 |
| 1080p | warp all | 0.90 / 0.89 | 0.84 / 0.83 |
| 1080p | remap 1 thread | 0.90 / 0.90 | 0.89 / 0.89 |
| 1080p | remap all | **1.06 / 1.06** | 0.94 / 0.95 |
| A4 | warp 1 thread | 0.89 / 0.89 | 0.88 / 0.88 |
| A4 | warp all | 1.01 / 1.01 | 0.95 / 0.95 |
| A4 | remap 1 thread | 0.99 / 0.98 | 0.98 / 0.97 |
| A4 | remap all | **1.07 / 1.06** | 1.01 / 1.01 |

**Verdict.** `warp_perspective`, `warp_affine` and their `*_into` variants, and `remap_into`, pass every cell.
The allocating `remap` fails two cells (1080p and A4, all threads) by 1 to 2 points, reproducibly. The difference from
`remap_into` is allocating and zeroing the output picture. Not a Gap Record: nothing shows Rust cannot match it.
Not measured: x86_64.
