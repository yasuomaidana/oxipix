# Gap record: `median::median_blur` 3x3

Status: open, not proposed for acceptance (OXI-173). ADR-0006 item 9 asks for the technical reason Rust cannot match
the C version; that has not been established, so this record only says where the gap is and what was tried.

## Failing cells

RGB, ratio to OpenCV 5.1.0 `medianBlur` (tolerance 1.05), Apple M3, shared machine with a load of 8 to 23, probes of
this repository's public API against a C++ probe (not the guide harness). 5x5 passes every cell (0.35 to 0.77).

| size | 1 thread | all threads, `apple-pool` (default) | all threads, rayon |
|---|---|---|---|
| 451x300 | 1.00 | 0.61 | **1.24** |
| 640x480 | 1.03 | 0.65 | **1.25** |
| 1920x1080 | **1.10** | **1.10** | **1.33** |
| 3840x2160 | **1.06** | 1.05 | **1.07** |

One-thread cells move by about 0.05 between sessions.

## What each rung gave (ADR-0006 item 8)

- Autovectorised slices: not measured for this kernel.
- Explicit SIMD (`wide`): 3x3 went from about 24x to 1.00 to 1.10 on one thread.
- Threads (`bands`): passes with `apple-pool` except at 1080p. The rayon path stays behind at every size.
- `unsafe`: one unchecked unaligned load per group behind `OutBuf::write_groups_from`; it removed 16 bounds checks
  per group and most of the remaining one-thread gap.

## Tried without gain

- 16-byte lanes instead of 32.
- Sorting the shared column pair, or whole columns, into scratch lines first (fewer `min`/`max`, slower in practice).
- A shared step that leaves its four values partly unsorted (the per-row network then needs 14 or 18 operations
  instead of 10, more in total than now).
- Finer rayon bands (`threads * 1` and `threads * 4` instead of one band per thread).

## Open leads

- The interior loop is about 120 instructions, 84 of them `min`/`max`, per 64 output bytes. A kernel that shifts
  sorted columns between registers (NEON `ext`) would sort each column once without the store and reload that made
  the scratch-line version slower. It needs `std::arch` code per channel count.
- OpenCV's hot path was not disassembled, so how it spends fewer cycles per pixel is not known (ADR-0006 item 10).
- The rayon cells include the wake-up of the pool on every call; `apple-pool` exists for that reason.
