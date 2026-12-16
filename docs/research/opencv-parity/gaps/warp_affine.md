# Gap Record: `warp_affine` on all threads below one megapixel (OXI-165)

Status: **open**, awaiting the user's decision under ADR-0006 §9. One thread passes at every size measured, and
all threads passes from 1920x1080 up. The 512x512 and 640x480 all-thread cells do not.

## Failing cells

RGB, turned 30 degrees and scaled 0.6 about the centre, black border. Apple M3 (4 performance and 4 efficiency
cores), OpenCV 5.1.0 (Homebrew). Medians of 7 interleaved rounds, milliseconds, load average 4 to 9.

| size | 1 thread: oxipix before / after / OpenCV | r | all threads: before / after / OpenCV | r |
|---|---|---|---|---|
| 512x512 | 0.635 / 0.248 / 0.266 | 0.93 | 0.198 / 0.087 / 0.068 | **1.28** |
| 640x480 | 0.739 / 0.269 / 0.307 | 0.88 | 0.241 / 0.099 / 0.080 | **1.23** |
| 1920x1080 | 4.96 / 1.59 / 2.04 | 0.78 | 1.17 / 0.462 / 0.438 | 1.05 |
| 3840x2160 | 20.75 / 6.75 / 8.59 | 0.79 | 4.75 / 1.83 / 1.97 | 0.93 |

The RGBA cells of the adoption gate (256x256, 1080p, 4K, both modes) pass: r from 0.57 to 0.92.

## What each rung gave

1. Plain Rust: each affine row is located and blended only between the first and last column that read inside the
   source (bit for bit the same output), found by a search seeded where the row crosses the border.
2. and 3. NEON intrinsics for the 3- and 4-channel blend (`geometry/simd`), two pixels per vector, equal to the
   plain-Rust blend on every byte.
4. Threading: bands of 8 rows instead of 4 per thread. The crate's spinning pool (`bands.rs`) was tried and was
   worse when the caller is already a rayon worker (0.38 ms against 0.10 ms at 512x512).

## Why it still loses

The pixel work is not behind: on one thread oxipix is faster than OpenCV. What is left is the cost of starting
the threads. An empty parallel loop of 64 items, entered from a thread outside the rayon pool, takes 15 to 18
microseconds on this machine; the difference in the 512x512 cell is 19 microseconds, of a call of 68. OpenCV's
TBB runs part of the loop on the calling thread. A caller outside a rayon pool cannot take part in one, so
closing this needs a pool in which the caller works (as `bands.rs` has) that also behaves when called from a
rayon worker. That is a change to the shared pool, not to this kernel.

## Not measured

x86_64 speed (the NEON blend is not built there), discrete GPUs, pictures below 256x256 on all threads.
