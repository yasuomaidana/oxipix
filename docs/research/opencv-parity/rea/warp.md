# REA: OpenCV 5.1 bilinear `warpPerspective` and `remap` (8-bit, 4 channels) on arm64

Clean-room notes for OXI-119. They describe what OpenCV does; they contain no OpenCV code. OpenCV is
Apache-2.0; oxipix is MIT OR Apache-2.0. The oxipix kernel (`src/imgproc/geometry/bilinear.rs`) was written from
these notes and from measurements, not from the C++ source.

## Sources read

- OpenCV source at tag `5.1.0` (shallow clone): `modules/imgproc/src/imgwarp.cpp` (dispatch),
  `warp_kernels.simd.hpp` (the kernels), `warp_common.vector.hpp` (the per-channel macros).
- The installed Homebrew library `/opt/homebrew/opt/opencv/lib/libopencv_imgproc.dylib` (5.1.0): symbol table and
  `objdump -d` of the worker lambdas.
- `sample` (macOS profiler) on a loop of `cv::warpPerspective` / `cv::remap`, 1920x1080 RGBA, one thread.

## Which path runs on this machine

- The library links KleidiCV (`kleidicv::hal::warp_perspective`, `kleidicv::hal::remap_f32`), but the sampled stack
  of a 4-channel `CV_8UC4` warp and remap with float maps is `cv::cpu_baseline::warpPerspectiveLinearInvoker_8UC4`
  and `cv::cpu_baseline::remapLinearInvoker_8UC4`. KleidiCV's routines are not used for 4-channel input here;
  the work is OpenCV's own universal-intrinsics code compiled for the NEON baseline.
- The default algorithm hint is "accurate", so the `...LinearApprox...` variants (half-float arithmetic) are not
  taken.
- The old fixed-point path (`INTER_BITS = 5`, 32x32 weight table, `remapBilinear`) is no longer what
  `warpPerspective` uses for 8-bit 1/3/4-channel input in 5.x.

## Algorithm (4 channels, bilinear, constant border)

1. Rows are split by `parallel_for_` (GCD on macOS). Each worker walks its rows.
2. Per row the source position is computed in `f32`, row-incremental: the row-constant part of the numerators and
   denominator is set once, then 8 destination pixels at a time (two 4-lane vectors) get
   `x' = fma(M0, x, rowx)`, `y' = ...`, `w = ...`, and a true vector **division** (`fdiv.4s`) for each of `x'/w`
   and `y'/w` (no reciprocal approximation).
3. `floor` (`fcvtms`) gives the integer top-left pixel; the fractions are `pos - floor(pos)` in `f32`.
4. An "inner" test checks that all 8 pixels have their 2x2 neighbourhood inside the picture (unsigned compares of
   the integer column and row against `width - 1` and `height - 2`). The byte offset of each top-left pixel is
   computed in vector code (`row * step + col * 4`) and stored to a small array.
5. Fast path (all 8 inner): per pixel, the 4 channels are one 4-lane vector. Two 4-byte loads for the top pair and
   two for the bottom pair, each widened u8 -> u32 -> `f32` (`zip1/bic/ushll/ucvtf` in the binary), then three
   fused multiply-adds with the fractions broadcast: `top = p00 + fx (p10 - p00)`, `bottom = ...`,
   `value = top + fy (bottom - top)`. Round to nearest (`fcvtns`), saturating narrow to u8, store 2 pixels at a
   time.
6. Slow path (any pixel near or outside the border): neighbours are gathered one by one into a planar buffer with
   border handling (constant value for outside neighbours, which also blends partially-outside pixels with the
   border value), then the same `f32` arithmetic on planar vectors.
7. `remap` with two `CV_32FC1` maps is identical except that steps 2-3 load the positions from the maps.

Constants: no fixed point at all; `f32` positions and weights; rounding to nearest at the end. Instruction mix of
the warp worker (`objdump`): 42 `fmla.4s`, 32 `ucvtf.4s`, 4 `fdiv.4s` in the vector body, plus many scalar loads.
Measured on one thread at 256x256 (`/usr/bin/time -l`, net of process start-up): about 45 instructions and 10-14
cycles per destination pixel for both warp and remap.

## Differences from oxipix, and what Rust needs

- OpenCV blends partially-outside pixels with the border colour; oxipix (by its documented contract) makes any
  position outside `[0, w-1] x [0, h-1]` black and clamps the neighbours of positions on the last row/column. The
  results differ only on the one-pixel rim.
- OpenCV keeps the neighbours in `f32`; oxipix uses fixed point (8 fractional bits across, 12 down) with 16-bit
  horizontal and 32-bit vertical lanes, which keeps every channel within one level of the `f32` blend and lets
  LLVM pack 8-16 pixels per vector (`ld4`/`st4`, `usubl`, `mla.8h`, `umull`/`addhn`, `rshrn`).
- Nothing in OpenCV's path needs intrinsics that safe Rust cannot reach: the per-row `f32` map vectorises, and the
  gather is scalar loads in both. The pieces that mattered in Rust were: no short-circuit `&&` in the inside test
  (it turned the position loop into scalar branches), no per-neighbour bounds checks (one window slice per pixel),
  and 32-bit weight lanes in the position pass (no mask narrowing).
- OpenCV's multi-thread scaling at A4 (2480x3508) is better than oxipix's rayon bands; see the measurements in the
  OXI-119 report and the gap record if one is written.

## Threading (added for the A4 all-threads cells)

- Both kernels call `parallel_for_(Range(0, rows), worker)` with the default stripe count. In
  `modules/core/src/parallel.cpp` a default (non-positive) stripe count becomes one stripe per destination row.
- The Homebrew build links oneTBB (`otool -L libopencv_core.dylib` lists `libtbb.12.dylib`), so the rows go to
  TBB's `parallel_for` with its adaptive partitioner: ranges are split on demand and stolen by idle workers, so the
  last pieces are small and a slow efficiency core does not hold up the end of the call. GCD is the fallback only
  when TBB is absent.
- oxipix's `for_each_band` cuts the rows into `4 x threads` equal bands up front (32 bands on this 4P + 4E M3, 110
  rows each at A4). A band on an efficiency core takes about 2.5 times as long as on a performance core, so the
  tail can cost up to one band (about 3% of the single-thread time).
- Memory access is the same in both: each worker writes its destination rows in order and reads a diagonal strip of
  source rows. Neither tiles the destination into blocks for the 4-channel path.
