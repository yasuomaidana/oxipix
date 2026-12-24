# Open investigation: allocating remap on all threads (OXI-119)

**Update, quiet machine (2026-12-02):** the cells below that swung under load now resolve; see
[`../results/gate/warp.md`](../results/gate/warp.md). Only the allocating `remap` fails, at 1.06 to 1.07 (1080p and A4,
all threads). The tables below are from the loaded sessions.

This is not a Gap Record (ADR-0006 §9): no technical reason that Rust cannot match OpenCV has been shown. It records where the gate stands and what is still to try (per-row dynamic scheduling, uninitialised output buffers).

Status: **open**. The single-thread cells and the 256 and 1080p all-thread cells meet the gate (oxipix time is at
most 1.05 times OpenCV 5.1.0's). The A4 (2480x3508 RGBA) all-thread cells for `warp_perspective` and `remap` do not
meet it in every paired round.

**Update (OXI-165):** `warp_affine` and the colour blend were rewritten, and the warps now run on bands of 8 rows,
which resolved next step 2 (1080p and 4K all-thread cells of `warp_affine` went from about 1.4 to about 1.1 by
lower quartile when only the band size changed). OXI-170 then let
callers outside the pool take bands and run on the Apple pool, and OXI-176 closed the rest (bands zeroed by the
filling thread for every warp, spinning on the band lock and for the last helpers), so `warp_affine` has no gap left.

## Setup

- Apple M3 (4 performance and 4 efficiency cores), shared machine; runs through `scratchpad/queue/bench-queue.sh`
  (load average under 10 at start).
- OpenCV: `bench3.cpp` (copy of the guide's `bench2.cpp`), `cv::warpPerspective` with `WARP_INVERSE_MAP` and
  `cv::remap` with two `CV_32FC1` maps, default threads (8, oneTBB), wall clock, lower quartile of 25 runs.
- oxipix: `examples/prof_warp.rs`, same picture, quad and timing rule, rayon pool of 8 threads.
- Kernel: rung 1 (plain safe Rust, `src/imgproc/geometry/bilinear.rs`).

## Failing cells (ratio = oxipix / OpenCV, wall time)

| Session (load) | warp A4 8T | remap A4 8T |
|---|---|---|
| 1 (about 4.5), rounds 1-2 | 1.30, 1.19 | 1.32, 1.13 |
| 2 (about 9), rounds 1-3 | 1.01, 0.81, 0.99 | 1.13, 0.81, 1.10 |
| 3 (about 9), rounds 1-3 | 0.91, 0.98, 1.20 | 0.96, 1.04, 1.23 |

Session 2 ran a build that cut the rows into 16 bands per thread instead of 4; it was not clearly better and was
reverted. The same cell swings from 0.81 to 1.32 between rounds, so wall time at this size cannot be resolved on
this machine. A cell counts as a pass only when every round passes, so these cells **fail**.

With the new `warp_perspective_into` / `remap_into`, which reuse the destination picture and so skip allocating
and zeroing 35 MB, session 3 gave warp 0.82, 0.93, 0.84 and remap 0.93, 1.05, 1.00.

## What each rung gave

- Rung 1 (plain Rust): single-thread A4 0.89-0.93 (warp) and 0.98-0.99 (remap), so the arithmetic is not behind.
  At 256x256 on one thread it retires about 49 instructions and takes about 10 cycles per pixel, against OpenCV's
  45 instructions and 10-14 cycles (`/usr/bin/time -l`, net of start-up).
- Rungs 2 and 3 (SIMD crate, intrinsics): **not tried.** The deficit is not in instruction count: the same code is
  at parity or faster on one thread, and it scales worse only at the largest size. Wider or hand-written vectors
  speed up the per-pixel work, which is not what is missing here.

## Not memory bandwidth

Bytes moved per destination pixel: warp reads about 4 bytes of source (each source pixel about once) and writes 4
(plus up to 4 for the write-allocate read), so 8-12 B/px. Remap adds an 8-byte map entry, so 16-20 B/px. At A4
(8.7 Mpx) that is 70-104 MB for warp and 139-174 MB for remap. In about 6.5 ms this is 11-16 GB/s and 21-27 GB/s.
The M3's DRAM bandwidth is about 100 GB/s, and OpenCV moves the same bytes in the same time. So neither library is
at the bandwidth limit, and bandwidth does not explain the difference.

## Likely cause (not proven)

- Work split. OpenCV gives oneTBB one stripe per row and lets its adaptive partitioner split and steal ranges
  ([`../rea/warp.md`](../rea/warp.md)). `for_each_band` cuts 32 equal bands up front, so a band left on an
  efficiency core at the end delays the call. Trying 16 bands per thread did not settle it within the noise.
- The allocating API pays for a fresh zeroed 35 MB picture on every call (page faults on first write). OpenCV's
  `cv::Mat` reuses the freed block from `malloc`. The `_into` variants remove this cost and do better than OpenCV
  in most rounds.

## Next steps

1. Rerun `scratchpad/k1/paired.sh <prof_warp>` when the machine is quiet (load average under 2) with 10 or more
   rounds. Report the median ratio as well as the worst round.
2. Try per-row rayon items with `with_min_len` (adaptive splitting like TBB) for the warp kernels only.
3. Make callers that run warps in a loop (mosaic, undistort) use the `_into` variants.
