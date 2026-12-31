# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

## [0.3.1] - 2026-12-31

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.3.0] - 2026-12-31

### Added

- `coverage::coverage`: for each channel of an 8-bit or 16-bit picture, the sum of its values weighted by alpha and the number
  of pixels above a threshold, over the whole picture or a mask, as exact integers, with the mean as a fraction of
  full scale and in parts per million. `coverage::coverage_samples` takes a slice, for four channels without alpha (OXI-197).
- `hough::hough_lines_with` with `LineParams`, `Line` and `LineError`: `cv::HoughLines` with `rho`, `theta`, `min_theta`,
  `max_theta` and `threshold`, equal to OpenCV 5.1.0 in lines, votes and order on arm64 and x86_64. Steps that need more
  than 256 MiB of votes are refused (OXI-219).
- `hough::hough_sharpness`: the sum of the squared votes of every angle, from the same kernel. OpenCV has no counterpart
  (OXI-219).
- `median::median_blur` with radius 1 and 2 uses AVX2 lanes on x86_64 CPUs that have them, detected at run time; the
  output is unchanged (OXI-173).
- `thin::thin_regions`: the parts of a binary mask that are thinner than a given width and the gaps in its background
  that are, each with its area, bounding box, width and location, the thinnest first (issue 29).
- `morph::edge_band`: the band along the edge of a mask, its dilation by an outer width minus its erosion by an inner
  width, with everything outside the picture counted as not set in both steps (issue 42).
- `morph::erode_with_border` with `morph::Border`: erosion with a chosen rule for the pixels outside the picture.
  `Border::Ignored`, the default, is the rule of `erode`; with `Border::Empty` they count as 0, so a shape that touches
  the frame is eroded from the frame too, as `cv::erode` does with a constant border of 0. `Border` is
  `#[non_exhaustive]`: more rules may be added (issue 41).
- `blur::gaussian_blur_into` and `gaussian_blur_radius_into`: the Gaussian blur into a picture the caller keeps, with
  the bytes of `gaussian_blur`. With `warp::warp_affine_into`, a warp followed by a blur then allocates no picture for
  a call. It matters on Linux with glibc, which gives the two pictures of such a call back to the system when they
  are freed, so that the next call takes a page fault for every 4 KB again: 4032 a call at 1920x1080 RGBA and none
  with both pictures kept, which on hosted x86_64 machines was 7.3-9.5 ms against 2.3-3.5 ms for a call from a
  rayon pool. The library keeps no memory between calls: what is held is the caller's two pictures (8.3 MB each at
  1920x1080 RGBA, 33.2 MB each at 3840x2160), freed when the caller drops them. Windows of up to 33 taps
  (`sigma <= 8`) allocate no picture; wider ones still build the pictures of `gaussian_blur` and copy (OXI-223).
- `filter2d::IntegerKernel`: the integer form of a kernel whose weights are small whole multiples of one scale (a box,
  a binomial Gaussian, a sharpen or derivative kernel with negative weights), built only when its bytes provably equal those of the `f32` reference (OXI-182).
- `threshold::adaptive_threshold`: `cv::adaptiveThreshold` with the window mean and a constant offset, byte-exact with
  OpenCV 5.1.0 up to a `blockSize` of 163 (OXI-191).
- `geometry::resize::resize_area` and `resize_area_into`: `cv::resize(..., INTER_AREA)` for 8-bit pictures of 1 to 4 channels at
  any ratio, byte-exact with OpenCV 5.1.0 on x86_64 and within one level of its arm64 builds (OXI-192).

### Performance

- `morph`: the fold of two rows takes four vectors a turn, as OpenCV's filters do. Windows above radius 15 take less time
  on x86_64, and where the linker puts that loop hardly matters: with one vector a turn and the loop across two cache
  lines they took up to two fifths more time on AMD processors. Every output byte is unchanged (OXI-198).
- `blur::gaussian_blur`, `gaussian_blur_radius`, their `_into` forms and `sharpen::unsharp_mask` with windows of 11 to
  33 taps (`sigma` above 2 and up to 8): one pass over a ring of rows, as for the windows of up to 9 taps and as
  `cv::GaussianBlur` does it, with the two taps that share a weight added before the multiply. The sums are written
  with the vector instructions of each CPU (NEON on arm64, SSE2 on x86_64 and AVX2 where the CPU reports it), so
  their speed does not depend on how the compiler splits the crate. A picture goes to more than one thread from
  `2^18 * 5 / taps` bytes (macOS: from 2^18), in two bands for each thread. Before, these windows took two passes
  over the whole picture with one sweep of a row for every tap, an intermediate picture and a float rounding. Every
  output byte is unchanged. Windows of more than 33 taps keep that path (OXI-223).
- `blur::gaussian_blur` and `blur::gaussian_blur_radius`: the row filters are compiled once, inside this crate
  (`gaussian_bytes`), and the generic functions are a small front. Their speed no longer depends on the calling crate's
  other code or on `codegen-units` in its profile. Output unchanged (OXI-224).
- `geometry::warp_affine` of RGB and RGBA pictures on x86_64 with AVX2: a row is located in registers, offsets and
  weights only, its neighbours go straight from the picture into registers (collected chunk by chunk first from 4 MB
  of source), and the ends of a row are found eight columns at a time. On one thread it takes 8 to 20 percent less time
  on the hosted runners. Every output byte is unchanged, and no other target changes (OXI-225).
- `arith::convert_scale` splits pictures from 2^17 elements among threads off macOS (before: 2^18), so a 256x256 RGB
  picture no longer runs on one thread on Linux. Every output byte is unchanged (OXI-194).
- `threshold::adaptive_threshold`: the row loops run on AVX2 where an x86_64 CPU has it. Every output byte is unchanged
  (OXI-191).
- `geometry::resize`: a resize too small to be split no longer starts rayon's global pool, so a program can still set
  it up afterwards (OXI-192).
- `blur::box_blur`: running sums instead of one pass per tap, so the time hardly depends on the radius, with AVX2 where
  the CPU has it and without a whole intermediate picture. It keeps to the threads of the caller's rayon pool, also with
  `apple-pool`. Every output byte is unchanged (OXI-210).
- `hough::hough_lines`: the cells of four points at a time without a call per point, which the baseline of x86_64 needs
  for `f32::round`, and votes for neighbouring points no longer wait for each other. It keeps to the threads of the
  caller's rayon pool, also with `apple-pool` (OXI-212).
- `components::connected_components_with_stats`: with `parallel`, bands of rows are labelled on their own and joined, and
  the labels are written in bands. One thread makes a single pass. Labels and statistics are unchanged (OXI-212).
- `sharpen::unsharp_mask`: each row is sharpened right after it is blurred, in one buffer and in vectors on every thread
  (with `parallel` the loop was not vectorised), with AVX2 where the CPU has it. It keeps to the threads of the caller's
  rayon pool, also with `apple-pool`. Every output byte is unchanged (OXI-212).
- `blur::gaussian_blur` and `blur::gaussian_blur_radius` with a radius of 1 to 4 use AVX2 where the CPU has it, compute
  the end of a row in a whole vector too, and the output is cleared by the threads that fill it. Every output byte is
  unchanged (OXI-212).
- `morph`: windows up to radius 15 are folded without a doubling table, two output rows at a time up to radius 7, and
  opening, closing and the hats keep no whole intermediate picture at any thread count. In a rayon pool of one thread
  the filters stay on that thread, also with `apple-pool`. Every output byte is unchanged (OXI-186).
- On x86_64 processors with AVX2, `geometry::warp::remap`, `warp_affine` and `warp_perspective` locate the source
  positions on vectors and blend 3- and 4-channel pixels eight at a time. Every output byte is unchanged (OXI-189).
- On x86_64, the AVX2 blend of the warps and `remap` loads the neighbours of a whole chunk before it blends them, a new
  picture is written once into memory that was not cleared, and `remap` of a source of 16 MB or more asks the processor
  for the source lines of the rows ahead. A warp or `remap` into 16 MB or more that is called from outside a rayon
  pool runs inside it, where each thread fills long runs of rows. Every output byte is unchanged (OXI-189).
- The warps and `remap` keep one scratch space for a band of rows, not one for every row, and an affine row finds
  the columns that read the source without a search when the row does not cross a border of it. On x86_64 the AVX2
  kernel is chosen once for a picture, a chunk is located in whole groups of eight pixels, its offsets are worked
  out before its neighbours are loaded, the two neighbours of a row are subtracted in one step, and a picture of at
  most 2^22 columns and 2^18 rows converts its positions to fixed point in a third of the instructions. Every
  output byte is unchanged (OXI-189).
- On x86_64 off Apple targets, with `parallel`, up to three threads of the rayon pool keep looking for work for
  300 µs after a warp or `remap` into 256 KB to 4 MB, then sleep as before; no thread is created and nothing is
  kept awake longer. A processor that has been idle for about 2 ms takes more than 100 µs to wake, and OpenCV's
  threads look for work for about 1 ms after a call. Measured on hosted 4-thread runners, `remap` into 451x300
  called every 2 ms on a Xeon 6975P-C: 155 µs without and 122 µs with it (OpenCV 132 µs); on EPYC 7763, 9V74 and
  9V45 and on Xeon 8370C the time is the same with and without it, and so it is everywhere at a call every 3 ms or
  slower and in a tight loop. The price is processor time, summed over all threads, for each call into 451x300:
  0.89 ms without and 1.51 ms with it on an EPYC 9V74 (OpenCV 3.04 ms), 1.09 and 1.73 ms on an EPYC 7763 (OpenCV
  3.68 ms), 1.24 and 1.97 ms on a Xeon 8370C (OpenCV 2.60 ms) for a single call or one every 100 ms; 0.53 and
  1.04 ms at one call every 1 ms on the EPYC 9V74 (OpenCV 2.51 ms) (OXI-189).
- `geometry::warp::warp_perspective`: the NEON blend takes four pixels at a time (shared with the other warps and
  `remap`), and a new picture is cleared by the threads that fill it (OXI-170).
- With `apple-pool`, a warp or `remap` called from outside a rayon pool runs on the spinning worker pool, whose
  threads do not have to be woken (OXI-170).
- `geometry::warp::remap`: runs of pixels outside the source are neither located nor blended, and the output of `remap` and
  `warp_affine` is cleared by the threads that fill it (OXI-176).

### Changed

- **Breaking:** `LineError` and `OrbError` are `#[non_exhaustive]`, so later kinds of errors break no caller. A `match` outside the
  crate needs a `_` arm (OXI-231).
- Minimum supported Rust version (`rust-version`) is now 1.90 (before: 1.89), for `wide` 1.8.
- `hough::hough_lines` now has the votes of OpenCV 5.1.0. Three things differed: OpenCV adds up its angles in `f32`
  instead of multiplying, rounds halves to the even distance instead of away from zero, and its arm64 builds round
  `x * cos + y * sin` once instead of twice (OXI-219).
- `hough::hough_lines` orders lines with equal votes by `theta` and then by `rho`, as OpenCV does, instead of by `rho`
  first. The set of lines is unchanged (OXI-212).
- **Breaking with `default-features = false`:** `template::match_template` and the module `phase` are behind the new
  feature `fft`, which is on by default; add `"fft"` to your features to keep them. `zaft` and `num-complex` are now
  optional. `template::{Method, Scores}` need no feature. Nothing changes with default features (OXI-216).
- `filter2d::filter2d` with such a kernel of 3, 5 or 7 taps a side sums the taps in 16-bit integers (a horizontal then
  a vertical pass for a separable one) and runs on row bands with `parallel`. Every output byte is unchanged
  (OXI-182).
- `resize` is faster. On AArch64 `ResizeCompat::Exact` computes the rows first and picks the sources of eight output
  bytes with two table lookups (about four times faster on grey, three on colour); `ResizeCompat::Portable` resamples sixteen
  bytes per step on NEON and blends rows in vector code; the setups of the latest resizes (taps and gather windows)
  are kept; the halving by two works on a whole band; the work runs in 32 KB stripes that the calling thread helps
  with; a grey picture shrunk by two loads even and odd bytes with one de-interleaving load. With `parallel` and
  without `apple-pool` on Apple targets, every thread of the rayon pool takes the next stripe that is left (a counter,
  no parallel iterator), and the threads keep looking for work for 300 µs after a resize. On Apple targets an output
  past 1.5 MB is cut in 48 stripes, not 128. Off Apple, the halving on AArch64 asks for its source rows 1 KB ahead.
  Every output byte is unchanged (OXI-187).
- `equalize::equalize_hist` is faster: the lookup of every pixel uses NEON `tbl` on AArch64, and with `parallel` the
  histogram and the lookup run on row bands from a quarter of a megapixel. Every output byte is unchanged (OXI-180).
- `threshold::histogram`, `threshold::otsu_level` and `equalize::equalize_hist` are faster (up to 30 % on photos with
  large flat areas): sixteen sub-histograms spaced off a power of two, filled from 16-byte reads. The counts and every
  output byte are unchanged (OXI-181).
- `blur::gaussian_blur` and `blur::gaussian_blur_radius` with a radius of 1 to 4 (3 to 9 taps) are faster: all taps
  are summed in one pass in 16-bit fixed point and only the rows the vertical pass needs are kept. Every output byte
  is unchanged (OXI-172).
- `canny::canny` and `canny::canny_from_gradients` are faster on one thread, and with `parallel` the gradient,
  non-maximum suppression and hysteresis run on the worker threads. The edge maps are unchanged (OXI-169).
- `hough::hough_lines` is faster on one thread (the votes are counted one angle at a time), and with `parallel` the
  angles are split over the worker threads. The lines and their order are unchanged (OXI-164).
- `hough::hough_circles` finds each centre's radius from the edge pixels in the square around it (a row index of the
  edge list) instead of from all of them, and with `parallel` the votes are counted on the worker threads, band by
  band. The circles and their order are unchanged (OXI-179).
- `gradient::laplacian` sums three rows in one pass instead of building intermediate planes, `gradient::normalize_abs`
  divides in vectorisable `f32`, and both run on row bands with `parallel`. Every output value is unchanged (OXI-174).
- `morph::{erode, dilate}` (and so opening, closing, the hats and the gradient) are faster and, with `parallel`,
  run large pictures on several threads. Outputs are unchanged (OXI-162).
- `morph::{open, close, top_hat, black_hat, gradient}` subtract on the same threads as the filters, and on one
  thread radii up to 3 keep no whole intermediate picture. Outputs are unchanged (OXI-168).
- `warp_affine` skips the destination pixels outside the source, and the bilinear blend of 3- and 4-channel pictures
  (the warps and `remap`) uses NEON on aarch64. Outputs are unchanged (OXI-165).
- With `apple-pool`, the small-window Gaussian blur runs its bands on the same spinning worker pool as the Canny bands
  that follow it, so `canny::canny` is no longer slower than without `apple-pool`, and the blur itself is up to twice
  as fast from 640x480 up. Canny cuts a large picture in at most 32 bands, and its last pass and the votes of
  `hough::hough_lines` run on the same pool, so the pipeline never has two pools at work. Outputs are unchanged
  (OXI-178).
- `quality::ssim` (OXI-171): one pass over the pictures that keeps eleven rows, threaded over bands of rows with
  `parallel`. The pixels are centred on 128 and the window maths runs in `f32`, summed in `f64`. Values move by at
  most about 1e-4 against 0.2.1, and are closer to the exact definition.
- `distance::euclidean` (OXI-160): the column pass sweeps whole rows and the row pass works on runs of non-zero
  pixels; both use the threads with `parallel`. The values do not change.
- Without `apple-pool`, the short kernels share eight bands per thread with the calling thread; outputs unchanged
  (OXI-177).
- `imgproc::median::median_blur` with radius 1 and 2 works on the interleaved bytes, shares the sorted columns between
  neighbouring windows and two output rows, and runs rows on the worker threads (`parallel`); same output, several times
  faster (OXI-158, OXI-173).

## [0.2.1] - 2026-12-15

### Added

- `imgproc::orb` (OXI-153, OXI-154): the ORB detector and descriptor, equal to `cv::ORB` of OpenCV 5.1.0 keypoint for
  keypoint and byte for byte on macOS arm64 and Linux x86_64 and arm64, each against OpenCV built there. Within 1.05
  times the time of `cv::ORB` at 256x256, 1080p and 4K on those platforms. `WTA_K` 3 and 4 are refused.
- `ResizeCompat::Exact` (OXI-151): `cv::resize` with `INTER_LINEAR_EXACT` on 8-bit pictures of 1 to 4 channels,
  byte-exact. `ResizeCompat` is not `#[non_exhaustive]`, so a `match` on it without a wildcard needs a new arm.

## [0.2.0] - 2026-12-14

### Added

- `imgproc::resize::{resize, resize_into}` with `ResizeCompat::{Portable, KleidiCv}` (OXI-145): `cv::resize` with
  `INTER_LINEAR` on 8-bit pictures of 1 to 4 channels, byte-identical to OpenCV 5.1.0 in two modes. `Portable` is
  OpenCV's own generic code (what x86_64 and plain builds produce); `KleidiCv` is Homebrew OpenCV on Apple silicon
  with its default threads (KleidiCV, then Carotene, then the generic code for the sizes they decline). NEON on
  aarch64 and AVX2 (run-time detected) on x86_64; threaded with the `parallel` feature.
- `apple-pool` feature (on by default, effective only on Apple targets with `parallel`): the Apple worker pool is
  optional. Without it the pool, its `unsafe` code and `Box::leak` are not compiled and bands use the portable path
  (ADR-0006 unsafe containment) (OXI-130).
- `oxipix-imgproc` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
- `features::fast(image, threshold, non_max_suppression)`: `cv::FAST` (`TYPE_9_16`) exactly (corners, responses
  and order) and threaded with `parallel` (OXI-132). Timings against OpenCV 5.1.0 (at most 1.03x in every measured
  cell) are indicative only, taken under load; the ADR-0006 gate is undecided. Uses the `wide` crate; the portable
  `wide` path has no `unsafe`, which is confined to `detect/simd` (AVX2 and ring loads).
- `pyramid::pyr_up` and `pyr_up_into`: double both sides with a binomial blur, bit-exact with `cv::pyrUp` (default
  arguments) for 1 to 4 channels, multithreaded with `parallel` (OXI-142).
  Explicit SIMD is AVX2 only: there is no NEON kernel, so aarch64 uses autovectorised scalar code and the speed
  claim is AVX2-only.

### Changed

- **FAST behaviour** (OXI-132): `Corner::score` is now OpenCV's response (the largest threshold at which the pixel
  is still a corner), not the sum of the ring differences above the threshold, so `strongest` may pick other
  corners. `fast9` also lists corners whose score is 0 (only possible at threshold 0).
- `features::suppress_non_max` keeps a corner only when its score is strictly above all eight neighbours': equal
  neighbours now remove each other (they used to be resolved by position), and score 0 is always dropped.
- `features::brief` is faster; its output is unchanged.
- `pyramid::pyr_down` mirrors the border (`BORDER_REFLECT_101`) instead of replicating it, and is now bit-exact with
  `cv::pyrDown` (default arguments). Results change near the border only (OXI-130).

