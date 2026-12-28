# Gap record: `median::median_blur` 3x3

Status: open, not proposed for acceptance (OXI-173). What is left is the portable rayon path (`apple-pool` turned off).
See "Follow-up (OXI-188)" at the end for what changed after OXI-177 and what could not be settled.

## Failing cells

RGB, ratio to OpenCV 5.1.0 `medianBlur` (tolerance 1.05), Apple M3, shared machine with a load of 6 to 26, probes of
this repository's public API against a C++ probe (not the guide harness). 5x5 passes every cell.

Commit `f5e921d`, two sessions:

| size | 1 thread | all threads, `apple-pool` (default) | all threads, rayon |
|---|---|---|---|
| 451x300 | 0.88, 0.92 | 0.45, 0.50 | 0.96, **1.10** |
| 640x480 | 0.88, 0.90 | 0.56, 0.64 | 0.88, 1.03 |
| 1920x1080 | 0.92, 0.99 | 0.83, 0.82 | 0.94, 1.05 |
| 3840x2160 | 0.95, 1.01 | 0.81, 0.96 | 0.89, **1.09** |

Commit `468df78` has the same kernel with another group writer. Lowest and highest of three to six sessions, bold where
a session read above 1.05:

| size | 1 thread | all threads, `apple-pool` | all threads, rayon |
|---|---|---|---|
| 451x300 | 0.87 to 0.93 | 0.38 to 0.56 | **1.00 to 1.16** |
| 640x480 | 0.92 to 0.98 | 0.51 to 0.59 | **0.93 to 1.15** |
| 1920x1080 | 0.96 to 1.03 | 0.79 to 0.88 | **1.08 to 1.18** |
| 3840x2160 | **1.01 to 1.08** | 0.98 to 1.02 | **0.98 to 1.21** |

So no rayon cell passes reliably, and one-thread 4K has read above 1.05 before.

## Cause

The one-thread gap of the earlier version was a copy of two source rows per row pair (14% of the profile); the kernel
now loads from the source rows, see `../rea/median.md`. The same kernel passes on one thread and on `apple-pool`, so
what is left is the dispatch: rayon's workers yield and then sleep between calls and have to be woken, while the TBB
workers behind OpenCV stay awake. This path is shared by every kernel of the crate (`bands`), and the default
`apple-pool` feature exists to replace it on Apple targets.

## What each rung gave (ADR-0006 item 8)

- Explicit SIMD (`wide`): 3x3 went from about 24x to about 1.0 on one thread.
- Threads (`bands`): passes with `apple-pool` at every size; rayon does not at every size.
- `unsafe`: unaligned loads behind `Lines` / `Group`, checked once per lane group.

## Tried without gain

- 16-byte lanes instead of 32.
- Sorting the shared column pair, or whole columns, into scratch lines first (fewer `min`/`max`, slower in practice).
- A shared step that leaves its four values partly unsorted (the per-row network then needs 14 or 18 operations
  instead of 10, more in total than now).
- Finer rayon bands (`threads * 1` and `threads * 4` instead of one band per thread).
- The calling thread taking bands itself (`rayon::in_place_scope`).
- Fewer rayon threads (4 and 6 instead of 8): no consistent effect.

The cause of the higher one-thread 4K readings is not established: a profile shows every sample in the kernel loop, a
fresh output buffer costs the same as a reused one, and 16-byte lanes read the same.

## Follow-up (OXI-188)

On the stack of OXI-173, OXI-176 and OXI-177 (the caller takes bands, eight bands per thread):

- Sharing the bands of a pool thread the way those of an outside caller are shared, for every kernel, was tried and
  withdrawn: hosted before/after runs on Linux arm64 read `remap` 4K all threads 1.10 to 1.12 times as slow with it, in
  two runs. The median alone does it (`for_each_taken_band`).
- Hosted before/after for that (runs 52123008830, 52123011925, 52123015000), macOS arm64 without `apple-pool`, all
  threads: our time is 0.71 of before at 451x300, 0.70 at 640x480, 0.91 at 1080p and 0.99 at 4K. No Linux cell is
  slower in both passes of a run.
- Still above 1.05 on the hosted 3-vCPU macOS runner without `apple-pool`: 3x3 all threads at 1080p (0.42 ms against
  OpenCV's 0.34) and at times 640x480 and 4K. With `apple-pool` the same 1080p cell is at par (0.34 ms) and one thread
  is at or below OpenCV, so what remains is waking rayon's threads, not the kernel.
- Spaced cells on that runner are not repeatable: with identical code on both sides of a before/after, one build reads
  0.6 to 2.1 times the other, and a cell fails in one run and passes in the next.
- One thread: 1080p 0.66 to 0.67, 4K 0.97 to 1.01 (eleven rounds, load 7). The earlier 1.15 at 4K was load.
- Spaced calls (2 ms between calls) at 451x300 and 640x480 read from 0.7 to 1.7 across sessions with the same binary.
  OpenCV's own time doubles with the machine load, so the ratio moves with it. Fewer helpers woken (1 or 2 instead of
  7) read better in one quiet session (451x300 0.70 / 0.78 against 1.67), but a staged policy (one or two helpers
  first, the rest after 10 to 25 us) did not read better than the plain one in the later, busier sessions. Not
  adopted. Settling this needs an idle machine.
