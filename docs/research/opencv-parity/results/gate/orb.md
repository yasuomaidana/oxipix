# ORB against cv::ORB (OXI-154)

`orb::orb_detect_and_compute` with `OrbParams::default()` against `cv::ORB::create()->detectAndCompute`, OpenCV 5.1.0,
on the harness of `bench/opencv-gate` (an `orb_scene` probe: flat rectangles over a gradient, grey). r = lower quartile
of oxipix / lower quartile of OpenCV over 9 interleaved rounds (ADR-0006); single thread is CPU time, all threads is
wall time, built with `--features parallel`. The gate is r <= 1.05. Both sides found the same number of keypoints when
checked (198 at 256x256, 500 at 1080p and 4K); parity itself is checked by the crate's tests.

## Results

| Machine | 256² 1 thread | 256² all | 1080p 1 thread | 1080p all | 4K 1 thread | 4K all |
|---|---|---|---|---|---|---|
| Apple M3, local | 0.93 | 0.88 | 0.56 | 0.39 | 0.49 | 0.31 |
| macOS arm64 runner, run 1 / 2 | 0.72 / 0.67 | 0.69 / 0.63 | 0.54 / 0.56 | 0.46 / 0.44 | 0.45 / 0.46 | 0.36 / 0.34 |
| Linux arm64 runner, run 1 / 2 | 0.73 / 0.72 | 0.72 / 0.73 | 0.43 / 0.43 | 0.38 / 0.38 | 0.39 / 0.39 | 0.31 / 0.30 |
| Linux x86_64 runner, AMD EPYC 9V45 | **1.047** | 1.029 | 0.68 | 0.64 | 0.58 | 0.42 |
| Linux x86_64 runner, Intel Xeon 6975P-C | 0.96 | 0.96 | 0.61 | 0.65 | 0.50 | 0.47 |

Every cell passes.

## Limits

- The smallest x86_64 cell has little margin on the AMD runner (1.047). A slower-resampling CPU could put it above the
  gate; the largest remaining cost there is the horizontal pass of the exact resize.
- The local M3 run was made at a 1-minute load of 8.4 to 5.4, above ADR-0006's limit of 5.
- Hosted runners are shared machines with 3 or 4 virtual CPUs.
- Only the default parameters and one input were timed.

## Where the time went

The first port ran at r = 2.1 to 5. What closed the gap, in order of effect:

1. Blurring around each keypoint (or once over the box the keypoints sample) instead of every pyramid level.
2. Loops the compiler can vectorise for the Harris sums, the moments and the resize blend.
3. On x86_64, AVX2 versions of the blur and of the pattern rotation, chosen at run time. Baseline x86_64 has no
   rounding instruction, so `round_ties_even` was a library call per pattern point.
