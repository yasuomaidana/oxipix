# Gap Record: `arith::add_weighted` with weights that are not dyadic

Ticket OXI-163. ADR-0006 section 8, item 9. **Status: proposed, not accepted.**

## Scope

Weights that are multiples of a power of two and keep every sum within an `i16` (0.5/0.5, 0.25/0.75, 1/1, 1.5/-0.5)
take a 16-bit integer kernel and are not part of this record: they pass in every measured cell. All other weights,
such as 0.3/0.7, take the `f32` loop.

## Failing cells

RGB, `0.3, 0.7, 0`, `r = oxipix / OpenCV 5.1.0` with a fresh destination `Mat`. Apple M3, shared machine, load
average 4 to 11: indicative only.

| Size | 1 thread | all threads, portable bands | all threads, `apple-pool` (default) |
|---|---|---|---|
| 320x240 | **1.08** | **1.97** | **1.95** |
| 640x480 | **1.09** | **2.02** | 0.91 |
| 1920x1080 | **1.09** | **1.24** | 0.99 |
| 3840x2160 | **1.09** | 1.02 | 1.00 |

## What each rung gave

1. **Autovectorizable safe Rust.** The `clamp` before the cast is redundant (`as u8` saturates), and dropping it took
   320x240 on one thread from 0.057 to 0.041 ms against OpenCV's 0.038. The disassembly is 16 elements per iteration:
   widen, `ucvtf`, `fmul`, `fadd`, `fcvtau`, narrow. Loops over chunks of 32 and 64 did not change the time.
2. **Safe SIMD crate.** Not tried: rung 3 bounds what it could give.
3. **`core::arch` NEON.** The same operations written by hand, with equal output, took 0.044 ms against 0.041 ms for
   the autovectorized loop. Nothing adopted.

## Why it still loses

- **All threads, small pictures.** 320x240 RGB is 230,400 elements, below the 262,144 from which `bands.rs` threads on
  macOS, so it runs on one thread while OpenCV uses all of them. A lower floor is a shared setting of every kernel.
- **One thread, 8 to 9 %.** Not explained. The result is the rounded value of two separate `f32` multiplications and two
  additions; fusing them (`fmla`) would change outputs at ties. What OpenCV's loop does differently was not
  disassembled, so this record makes no claim that Rust cannot match it.

## Open

- A clean-room reading of the OpenCV hot path (ADR-0006 section 8, item 10).
- A fixed-point form for non-dyadic weights: it must equal the `f32` result on all 65,536 pairs, and checking that per
  call costs about as much as the kernel.
