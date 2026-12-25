# REA: OpenCV 5.1 `medianBlur`, 3x3, 8-bit 3 channels, on arm64

Notes for OXI-173. They describe what the installed library does; they contain no OpenCV or KleidiCV code. Both are
Apache-2.0; oxipix is MIT OR Apache-2.0.

One deviation from ADR-0006 item 10: the same session wrote these notes and changed the oxipix kernel. The C++ source
was not read. The only idea taken over is to load from the source rows instead of from copies; the comparison network
in oxipix comes from its own search.

## Sources read

- The installed Homebrew library `libopencv_imgproc.5.1.0.dylib`: `cv::getBuildInformation`, the symbol table and
  `objdump -d` of the 3x3 worker.
- `sample` (macOS profiler) on a loop of `cv::medianBlur`, 1920x1080 RGB, one thread and all threads.

## Which path runs on this machine

- The build has two custom HALs, carotene and KleidiCV (26.09). The sampled stack of a 3x3 `CV_8UC3` median is
  `cv::medianBlur` -> `kleidicv::hal::medianBlur` -> `kleidicv::neon::median_blur_sorting_network_stripe<unsigned
  char>`. OpenCV's own `medianBlur_SortNet` is linked but does not run, and no carotene routine is in the stack.
- Threading: `kleidicv::hal::parallel` cuts the rows into stripes for `cv::parallel_for_`. The parallel framework of
  this build is TBB 2023.2. In the all-thread profile the idle workers are in TBB's back-off loop (pause, then
  `swtch_pri`), so they are still awake when the next call arrives.

## Behaviour of the hot loop

1. Two output rows per step. Their two 3x3 windows cover four source rows.
2. 16 bytes per step. Twelve vector loads: the four rows, each at the byte offsets of the left, centre and right
   pixel. The loads come straight from the source picture; no row is copied or widened.
3. 44 byte-wise `min` / `max`, then one store into each of the two output rows. About 62 instructions per step, no
   call and no bounds check.
4. The end of a row is handled by a last step that overlaps the one before it.
5. The pixels whose window reaches past the left or right edge are computed separately, byte by byte, with the column
   clamped to the picture (replicated edge).

## Differences from oxipix, and what Rust needs

- The arithmetic is the same size: oxipix has 42 `min` / `max` per 16 output bytes of two rows, this loop has 44.
- oxipix copied two source rows per row pair into lines with an extra pixel at each end. A profile at 1920x1080 put
  14% of the samples in `memmove`, which is the whole one-thread gap. Loading from the source rows removes it; the
  groups at the two ends of a row are read from short copies, so no column is computed byte by byte.
- Safe Rust cannot express the unchecked loads; one checked constructor (`Lines::group` in `bands/simd.rs`) proves
  all loads of a lane group at once.
- The all-thread difference on oxipix's portable rayon path is not in the kernel. Rayon's workers yield and then sleep
  between calls, while TBB's stay awake. The default `apple-pool` feature keeps its workers spinning and does not
  have the gap.
