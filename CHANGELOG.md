# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-31

### Added

- `density`: `read_density` reads the physical pixel density a PNG (`pHYs`) or JPEG (JFIF) file records, from its header
  only; `encode_with_density` and `set_density` write one. Conversions to pixels per inch and per metre are exact
  fractions, and a malformed field is an error (OXI-199, issue 29).

## [0.3.0] - 2026-12-31

### Performance

- `blur::gaussian_blur` and `gaussian_blur_radius` are compiled once, inside oxipix-imgproc, behind a small generic
  front. Before, the row filters were compiled in the calling crate, so their speed changed with that crate's other code
  and with `codegen-units` in its profile (5 to 25 % between two callers was measured). Every output byte is unchanged.
  A CI job builds a calling crate with the default profile and with `codegen-units = 1` and checks both the Gaussian and
  the median filters (OXI-224).
- `blur::gaussian_blur` with windows of 11 to 33 taps (`sigma` above 2 and up to 8) filters in one pass over a ring of
  rows, as the smaller windows do, and no longer in two passes over the whole picture. Every output byte is unchanged
  (OXI-223).
- `arith::convert_scale` splits pictures from 2^17 elements among threads off macOS (before: 2^18), so a 256x256 RGB
  picture no longer runs on one thread on Linux. Every output byte is unchanged (OXI-194).

### Added

- `imgproc::coverage::{coverage, coverage_samples}`: the mean of each channel, weighted by alpha, and the number of pixels
  above a threshold, over a whole 8-bit or 16-bit picture or a mask, in exact integers (issue 29, OXI-197).
- `imgproc::hough::hough_lines_with`: `cv::HoughLines` with chosen steps of distance and angle, a range of angles and the
  votes of each line; lines, votes and order equal OpenCV 5.1.0 (OXI-219).
- `imgproc::hough::hough_sharpness`: the sum of the squared votes of every angle, which peaks at the tilt of a page of
  print (OXI-219).
- `imgproc::thin::thin_regions`: the parts of a binary mask that are thinner than a given width and the gaps in its
  background that are, each with its area, bounding box, width and location, the thinnest first (issue 29).
- `imgproc::morph::edge_band`: the band along the edge of a mask, its dilation by an outer width minus its erosion by an inner
  width, with everything outside the picture counted as not set in both steps (issue 42).
- `imgproc::morph::erode_with_border` with `morph::Border`: erosion with a chosen rule for the pixels outside the picture.
  `Border::Ignored`, the default, is the rule of `erode`; with `Border::Empty` they count as 0, so a shape that touches
  the frame is eroded from the frame too, as `cv::erode` does with a constant border of 0. `Border` is
  `#[non_exhaustive]`: more rules may be added (issue 41).
- `mosaic::map_rgb_planes`: `map_rgb_channels` for a closure that works on `GrayImage`s, without a copy per plane
  (OXI-210).
- `oxipix_gpu::ConvertScale` (with `imgproc`): `alpha * x + beta` on resident grey and RGBA pictures, equal to
  `imgproc::arith::convert_scale` byte for byte (OXI-159).
- `oxipix_gpu::AddWeighted` (with `imgproc`, native targets): `alpha * x + beta * y + gamma` of a chain's picture and a
  second resident one, equal to `imgproc::arith::add_weighted` byte for byte (OXI-163).
- `oxipix_gpu::{Erode, Dilate}`: rectangular morphology on resident grey pictures (OXI-162).
- `oxipix_gpu::{TopHat, BlackHat, Gradient}`: the composites as chain operations, without a readback (OXI-168).
- `oxipix_gpu::WarpAffine`: the affine warp as a GPU chain operation, byte-equal to the CPU (OXI-165).
- `core::rows::for_each_fine_band`: bands of eight rows, for kernels whose rows differ in cost (OXI-165).
- `oxipix_gpu::WarpHomography`: the perspective warp as a GPU chain operation, byte-equal to the CPU (OXI-170).
- `oxipix_gpu::Remap`: remap as a GPU chain operation, byte-equal to the CPU (OXI-176).
- `oxipix_gpu::InRangeHsv`: the same test as a GPU chain operation (OXI-167).
- `oxipix_gpu::ssim`: structural similarity of two resident grey pictures (OXI-171).
- `GpuChain::then_distance_transform`, `DistanceColumns` and `DistanceRows`: the exact Euclidean distance transform
  of a resident grey mask, bit for bit equal to the CPU (OXI-160).
- `vectorize::approx_closed_polygon`: `cv::approxPolyDP` for closed contours, point for point (OXI-212).
- `oxipix_gpu::Bilateral`: the bilateral filter as a chain operation on grey and RGBA pictures (OXI-161).
- `imgproc::threshold::adaptive_threshold`: `cv::adaptiveThreshold` with the window mean and a constant offset, byte-exact
  with OpenCV 5.1.0 up to a `blockSize` of 163 (OXI-191).
- `imgproc::resize::resize_area` and `resize_area_into`: `cv::resize(..., INTER_AREA)` for 8-bit pictures of 1 to 4 channels at
  any ratio, byte-exact with OpenCV 5.1.0 on x86_64 and within one level of its arm64 builds (OXI-192).
- `MedianBlur3x3` and `MedianBlur5x5` chain operations (with `imgproc`): per-channel medians of resident grey or RGBA
  pictures, byte-equal to `imgproc::median::median_blur` (OXI-158).

### Changed

- The performance tables of the READMEs are generated from the stored results of an `opencv-gate` run on macOS arm64,
  Linux arm64 and Linux x86_64 (`comparisons/opencv-gate/table.py`), and CI fails when they differ. The table timed by
  hand on one Apple M3 is removed.
- Minimum supported Rust version (`rust-version`) is now 1.90 (before: 1.89), for `wide` 1.8.
- `imgproc::clahe::clahe` shares its tables and pixels among threads from 256x256 (before: 512x512) and blends each
  pixel from one 32-bit read of interleaved tables instead of four byte reads, in blocks that vectorise. The output is byte for byte the same (OXI-193).
- `imgproc::gradient::sobel_x` computes the derivative in one pass into memory it does not zero first and, with
  `parallel`, splits large pictures among threads. On x86-64 CPUs with AVX2, it and `scale_abs` use 256-bit
  vectors. The results are unchanged (OXI-195).
- `imgproc::hough::hough_lines` and `oxipix_gpu::hough_lines` count single votes for the neighbouring distance where
  OpenCV 5.1.0 does, so lines near the threshold and the order of nearly equal lines can change (OXI-219).
- **Breaking with `default-features = false`:** the functions that need a Fourier transform are behind the new feature
  `fft`, which is on by default. Add `"fft"` to your features to keep `imgproc::template::match_template`,
  `imgproc::phase` and `mosaic::estimate_orthogonal_drift_ecc`. Without it `zaft`, `novtb`, `core_affinity` and
  `winapi` are no longer dependencies. Nothing changes with default features (OXI-216).
- Faster `mosaic` page functions with unchanged results (OXI-211): `unwarp_quad_rgba` of an upright quadrilateral copies rows,
  `detect_strip_overlap_zmad` ranks the overlaps with integers and computes the exact score only for the best ones,
  and `stitch_pair_vertical`, `stitch_pair_horizontal` and `stitch_frames_feathered` blend only the pixels that two
  sections or frames share. With `parallel` all of them use several threads on large pictures.
- Faster `imgproc::blur::box_blur`, at a cost that hardly grows with the radius; outputs unchanged (OXI-210).
- Faster `mosaic::map_rgb_channels` and `map_rgba_channels`, threaded with `parallel`; outputs unchanged (OXI-210).
- Faster `mosaic::rgba_to_luma_vec`, threaded with `parallel`; outputs unchanged (OXI-210).
- **`vectorize` returns different outlines, now those of OpenCV** (OXI-212, issue #4): `trace_moore_neighbor_contours`
  gives the contours of `cv::findContours`, holes included, and `vectorize_rgba_to_svg` their `cv::approxPolyDP` polygons.
  Before, holes gave small loops inside the ink, borders were followed several times and a contour ended after 1000
  steps. A page of text has about a third of the points. The [crate's README](crates/oxipix-vectorize/README.md) lists
  what equals OpenCV and what does not. The `vectorize` feature now builds `oxipix-imgproc` too.
- Faster `vectorize::otsu_threshold`; results are unchanged (OXI-212).
- `imgproc::hough::hough_lines` and `oxipix_gpu::hough_lines` order lines with equal votes by `theta` and then by `rho`,
  as OpenCV does, instead of by `rho` first. The set of lines is unchanged; code that keeps only the first lines can get
  another one of several equally strong lines (OXI-212).
- Faster `imgproc::hough::hough_lines` on x86_64 (OXI-212).
- `imgproc::components::connected_components_with_stats` is threaded with `parallel`; outputs unchanged (OXI-212).
- Faster `imgproc::sharpen::unsharp_mask`, above all with `parallel`; outputs unchanged (OXI-212).
- `hough_lines` and `unsharp_mask` keep to the threads of the caller's rayon pool, also with `apple-pool` (OXI-212).
- `imgproc::arith::convert_scale` scales in 16-bit integers and, with `parallel`, splits large pictures among
  threads. The results are unchanged (OXI-159).
- `imgproc::arith::add_weighted` blends in 16-bit integers when the weights are multiples of a power of two (0.5,
  0.25, 1.5); other weights keep the `f32` sum, which is narrowed in fewer steps and threaded from smaller pictures.
  The results are unchanged (OXI-163).
- With `parallel`, a rayon pool of one thread now runs the row bands on the calling thread instead of handing them to
  that thread (OXI-163).
- Faster `imgproc::morph` erosion and dilation, threaded with `parallel`; outputs unchanged (OXI-162).
- Faster `imgproc::morph` opening, closing, hats and gradient; outputs unchanged (OXI-168).
- Faster `imgproc::warp::warp_affine`, and faster colour `warp_perspective` and `remap` on aarch64; outputs
  unchanged (OXI-165).
- Faster `imgproc::warp::warp_perspective`: a four-pixel NEON blend on aarch64, and a new picture is cleared by the
  threads that fill it; outputs unchanged (OXI-170).
- `core::rows::for_each_fine_band` runs bands on the calling thread too, so short calls do not wait for the pool to
  wake (OXI-170).
- With `apple-pool`, a warp called from outside a rayon pool runs on the spinning worker pool (OXI-170).
- Faster `imgproc::warp::remap` (outside pixels are skipped, outputs cleared by the filling threads), and faster
  warps without `apple-pool` from outside a rayon pool (OXI-176).
- `imgproc::contours`: `find_contours` and `approx_poly_dp` are faster, with the same borders, point order and
  hierarchy. The label image is 16-bit (32-bit once a picture has more than about 32000 borders), border following
  reads without bounds checks and Douglas-Peucker works on integer distances (OXI-166).
- `imgproc::contours::find_contours` with `Retrieval::External` follows only the outermost borders instead of following
  every hole and nested shape and dropping them: about 25 times faster on dense noise, with the same output (OXI-166).
- `hough::hough_circles`: each centre reads its radius from the edge pixels around it (a row index of the edge list) instead of
  from all of them, and the votes are counted band by band on the worker threads with `parallel`. The circles are
  unchanged; 4K goes from 396 ms to 71 ms on one thread, and the 1080p and 4K cells that lost to OpenCV now win (OXI-179).
- `imgproc::threshold::in_range_hsv` is vectorised and runs on row bands with `parallel`; results are unchanged
  (OXI-167).
- `imgproc::quality::ssim` is within `cv`'s time for the same formula, on one thread and on all (OXI-171). Its value
  moves by at most about 1e-4, towards the exact definition.
- `distance::euclidean` is faster and uses the threads with `parallel`; its values do not change (OXI-160).
- `imgproc::bilateral::bilateral_filter` is faster (planar `f32` rows, 16 pixels at a time, weights shared between
  the two pixels of a pair). Outputs are unchanged (OXI-161).
- Without `apple-pool` (with `parallel`), `resize`, `pyr_down` and the other kernels on the short-kernel bands take
  eight bands per thread and the calling thread takes part, so fewer of their calls wait for the pool (OXI-177).
- `mosaic::stitch_panorama` registers photos of pages of text: ORB keypoints spread over the frame propose the maps,
  and block correlation refines them. Frames turned against each other, unevenly lit or full of repeated letters now
  stitch. A map is taken only when a survey of the shared part finds no print that contradicts it, seen from either
  frame, and when that part is large enough; a single changed digit or very faint print is often missed; an offset
  that is not the only good one is an error instead of a wrong panorama
  ([#96](https://github.com/yasuomaidana/oxipix/issues/96), OXI-193). The API is unchanged; results differ by parts of
  a pixel, some pairs with less than a fifth in common are now refused, and the error texts gain "look the same at
  more than one offset".
- `mosaic::stitch_panorama` keeps every pixel that a frame covers: the outermost rows and columns came out white when a frame's
  shorter side was 2048 pixels or more, or when its map was off by a fraction of a pixel (OXI-193).
- `mosaic::stitch_panorama` accepts photos whose noise is not the same all over: JPEG below about 8 megapixels, partly
  overexposed or whitened paper, a receipt on a dark table. Print is what neighbouring pixels have in common, more than
  in blank paper near by, not what exceeds one measure of the noise. Fewer pairs with other faint print below the same
  header are joined, and photos of 8 and 9 megapixels are compared at 3 megapixels instead of 2 (OXI-220).
- `imgproc::median::median_blur` with radius 1 and 2 works on the interleaved bytes, shares the sorted columns between
  neighbouring windows and two output rows, and runs rows on the worker threads (`parallel`); same output, several times
  faster (OXI-158, OXI-173).

## [0.2.1] - 2026-12-15

### Added

- `oxipix_gpu::orb::detect_and_compute`: ORB on a resident grey picture, equal to the CPU (OXI-155).
- `imgproc::orb`: the ORB detector and descriptor, equal to `cv::ORB` of OpenCV 5.1.0 keypoint for keypoint and
  byte for byte on macOS arm64 and Linux x86_64/arm64 (OXI-153).

- `ResizeCompat::Exact`: `cv::resize(..., INTER_LINEAR_EXACT)` for 8-bit pictures of 1 to 4 channels, byte-exact on
  every platform (OXI-151).

## [0.2.0] - 2026-12-14

### Added

- `apple-pool` feature (on by default, effective only on Apple targets with `parallel`): the spinning-then-parking worker
  pool is now optional. With `default-features = false` the pool, its `unsafe` code and `Box::leak` are not compiled and
  bands use the portable path (ADR-0006 unsafe containment) (OXI-130).

### Changed

- The READMEs and crate descriptions describe the workspace as OpenCV-style kernels, with the full inventory and the
  measured comparison with OpenCV, losses included (OXI-141).
- **`imgproc::pyramid::pyr_down` results change at the borders** (OXI-130): pixels outside the picture are now mirrored
  without repeating the edge (`BORDER_REFLECT_101`) instead of replicated, so the output is bit-exact with
  `cv::pyrDown` with its default arguments (checked against OpenCV 5.1.0). Output pixels away from the border are
  unchanged. It is also faster, with a NEON horizontal pass on aarch64. On Apple Silicon the work-stealing pool now cuts
  the output into ~32 KB stripes; in the OpenCV 5.1.0 gate run (indicative, load above 10) every channel count and
  size is at most 1.05 of OpenCV's time, one thread and all threads.
- **oxipix is now a workspace** (OXI-116): the code lives in `oxipix-core`, `oxipix-imgproc`, `oxipix-gpu`,
  `oxipix-mosaic` and `oxipix-vectorize`, released in lockstep, and `oxipix` re-exports them. Module paths
  (`oxipix::mosaic`, `oxipix::imgproc::...`) and feature names are unchanged.

- **`mosaic` no longer depends on `oximedia-cv`** (OXI-100). Its homography, warp, contour finder, ECC registration and
  panorama stitcher are replaced by `imgproc` kernels, and `deny.toml` bans `oximedia*`, `oxifft` and `oxiarc`. No public
  type exposed an `oximedia` type, but results change:
  - `estimate_orthogonal_drift_ecc` now returns the drift of a shifted strip (phase correlation of a centred window of
    at most 512 x 128 pixels). It used to return 0 for 1 to 3 px shifts (OXI-81). The result is the shift to add to the
    second picture's offset.
  - `auto_dewarp_dominant_quad` finds the largest outer contour of an Otsu mask, so filled pages and dark-on-light
    pages work, and a one-pixel outline is no longer reported as nested rings (OXI-82). It now crops to the page's
    bounding box; it used to keep a window of the whole picture's size that began at the page's corner.
  - `unwarp_quad_rgba` warps all four channels in one bilinear pass (2 to 3 times faster); a degenerate (for example
    collinear) quadrilateral is now an error, and pixels outside the source are transparent black on the CPU.
  - `stitch_frames_feathered` weights each pixel by its distance to the edge of its frame and returns an opaque canvas
    that is white where no frame reaches; offsets that overflow or give a canvas of over 2^29 pixels are errors.
- `imgproc::warp::warp_affine` and `warp_perspective` compute the source position row-incrementally with one
  reciprocal per pixel and a constant channel count, which can change a pixel by one level against the old division.

### Added

- `imgproc::features::fast`: `cv::FAST` (`TYPE_9_16`) exactly, threaded with `parallel` (OXI-132). **Behaviour
  changes:** `Corner::score` is now OpenCV's response and `suppress_non_max` removes equal neighbours, so
  `fast9` + `strongest` (and `stitch_panorama`) can pick other corners. `brief` is faster, with the same output. The FAST timings (at most 1.03x of OpenCV 5.1.0 in every measured cell) are indicative only: they were taken under load, and the ADR-0006 gate is still undecided.
- Chainable GPU operations (OXI-114): `gpu::GpuChain` on resident `gpu::GpuImage`s, with CPU twins. The hidden
  `GpuContext::chain`/`ChainOp` experiment is replaced; `GpuError` gains two variants. See the `oxipix-gpu` changelog.
- `imgproc::pyramid::pyr_up` and `pyr_up_into` (OXI-142): bit-exact with `cv::pyrUp` and its default arguments (checked
  against OpenCV 5.1.0), for 1 to 4 channels, multithreaded with `parallel`.
  Explicit SIMD is AVX2 only: there is no NEON kernel, so aarch64 uses autovectorised scalar code and the speed
  claim is AVX2-only.
- `imgproc::resize::{resize, resize_into}` with `ResizeCompat::{Portable, KleidiCv}` (OXI-145): `cv::resize` with
  `INTER_LINEAR` on 8-bit pictures of 1 to 4 channels, byte-identical to OpenCV 5.1.0 in two modes. `Portable` is
  OpenCV's own generic code (what x86_64 and plain builds produce); `KleidiCv` is Homebrew OpenCV on Apple silicon
  with its default threads (KleidiCV, then Carotene, then the generic code for the sizes they decline). NEON on
  aarch64 and AVX2 (run-time detected) on x86_64; threaded with the `parallel` feature.
- `mosaic::stitch_panorama`: FAST/BRIEF features, mutual matching, RANSAC homographies and a feathered blend of
  overlapping frames.
- `imgproc::phase::phase_correlate`: translation between two pictures by phase correlation (Hann window, zero-padding
  to 2/3/5-smooth sizes), with `cv::phaseCorrelate`'s estimator: the 5 x 5 weighted centroid around the peak, and
  `Shift::response` is the sum of those 5 x 5 normalised correlation values (OXI-120). Given the same window it agrees
  with OpenCV to 1e-6 px, except that whole-pixel shifts stay whole on odd padded sizes. Its FFTs (and those of
  `match_template`) use `zaft` instead of `realfft`/`rustfft` and run on the rayon pool with `parallel`.

- `imgproc` (default feature): OpenCV-style kernels on 8-bit images that the compiler can vectorise.
  Wave 1: `imgproc::template::match_template` (FFT cross-correlation with integral-image window energies; the four
  `imageproc` scores), `imgproc::morph` (`erode`, `dilate`, `open`, `close`, `top_hat`, `black_hat`, `gradient` with a
  rectangular window in `O(log window)` whole-row passes) and `imgproc::median::median_blur` (selection network over
  16 pixels at a time for 3x3 and 5x5 windows, window selection for larger radii).
- `imgproc` wave 2: `blur` (`box_blur`, `gaussian_blur`, integer separable passes in 16-bit lanes), `pyramid::pyr_down`
  (only the kept rows are filtered), `gradient` (`sobel_x`, `sobel_y`, `laplacian` into `i16`, `scale_abs`,
  `normalize_abs`), `canny` (integer direction sectors, stack-based hysteresis), `bilateral::bilateral_filter`
  (spatial and colour weight tables, as OpenCV) and `filter2d::filter2d` (tap-ordered `f32` multiply-add).
- `imgproc` wave 3: `arith` (`add_weighted`, `convert_scale`), `threshold` (histogram, Otsu, binary threshold, fused
  HSV range test), `equalize::equalize_hist`, `quality` (`mse`, `psnr`, `ssim`), `warp` (affine and perspective with
  bilinear sampling, `homography`), `features` (FAST-9 with wrap-around arcs, non-max suppression, BRIEF through an
  integral image, Hamming matching), `hough` (standard line transform with OpenCV's peak rule, gradient-method
  circles) and `distance` (exact Euclidean, city-block and chessboard transforms). The modules are grouped in
  `filter`, `detect`, `geometry` and `color` and re-exported as `imgproc::<name>`.
- `parallel` feature (off by default, needs `imgproc`): `box_blur`, `gaussian_blur`, `pyr_down`, `median_blur`,
  `bilateral_filter`, `warp_affine`, `warp_perspective` and `filter2d` split their output rows into bands and run them on
  the rayon pool, but only for at least about a quarter of a megapixel of output, so small pictures stay on the calling
  thread. Results are identical with and without the feature (tests force both paths). The thread count is the
  caller's rayon pool (`ThreadPoolBuilder::install`).
- Example `gpu_vs_threads`: the `gpu` 3x3 filter and perspective warp against the `imgproc` kernels on one and on all threads at small, medium and big pictures. On the reference machine the all-thread CPU kernels beat the GPU on the filter at every size, and the GPU beats the threaded CPU warp by about 1.3x at 2 and 8 megapixels.
- Benchmark `imgproc_vs_imageproc` and the dependencies `realfft` and `rustfft` (only with `imgproc`).

## [0.1.0] - 2026-11-24

First release on crates.io. Earlier `0.1.x` and `0.2.0` numbers were internal and were never published.

### Added

- `mosaic` (default feature): strip overlap detection (`detect_strip_overlap_zmad`), ECC drift estimation, quadrilateral
  unwarping (`unwarp_quad_rgba`, `auto_dewarp_dominant_quad`), pairwise and multi-frame feathered stitching, luma helpers.
- `vectorize` (default feature): Otsu thresholding, Moore-neighbour contour tracing, RDP simplification, SVG output.
- `gpu` (opt-in feature): wgpu 3x3 convolution and bilinear perspective warp through `GpuImageExt`, with a CPU fallback.
- Examples `unwarp_receipt`, `vectorize_svg` and `gpu_blur`; the README is the crate's rustdoc front page.
- Quality gates in CI: zero duplication, cyclomatic complexity 10 and cognitive 15, 500 lines per file, 100% line
  coverage, feature matrix, MSRV, rustdoc, cargo-deny and a package dry run.
- Golden-output tests that pin the behaviour of every public `mosaic` and `vectorize` function.

### Changed

- Minimum supported Rust version is 1.89.
- `thiserror` is an optional dependency, enabled by `mosaic` and `gpu`.

### Known limitations

- `estimate_orthogonal_drift_ecc` returned 0 for strips shifted by 1 to 3 px.
- `auto_dewarp_dominant_quad` finds an outlined page and crops to its bounding box.
- With `gpu`, `unwarp_quad_rgba` fills pixels outside the source with white; the CPU warp clamps to the edge.
- The Moore tracer stops a contour after 1000 steps.
