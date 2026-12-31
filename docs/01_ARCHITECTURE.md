# 01 — Architecture

| | |
|---|---|
| Status | Current (replaces the archived seven-crate design in [`archive/`](archive/)) |
| Applies to | the `oxipix` workspace |
| Decision record | [ADR-0001](adr/0001-single-crate-on-top-of-image.md), [ADR-0007](adr/0007-workspace-split.md) |

## 1. Shape of the workspace

oxipix is a **workspace of six crates**: five that hold the code and the `oxipix` facade that re-exports them as
modules. They build on the [`image`](https://crates.io/crates/image) crate's `ImageBuffer` and do not define their own
pixel container.

```mermaid
flowchart LR
    subgraph user[Your code]
        A[image::RgbaImage]
    end
    subgraph oxipix
        direction TB
        G["gpu (opt-in)<br/>GpuImageExt, GpuContext, gpu::cpu"]
        M["mosaic (default)<br/>registration, unwarp, stitch, luma"]
        V["vectorize (default)<br/>Otsu, outlines, polygons, SVG"]
        L[luma<br/>BT.601 shared]
    end
    A --> G
    A --> M
    A --> V
    M --> L
    V --> L
    V --> I
    M -. "gpu feature: single RGBA warp" .-> G
    G --> W[wgpu: Metal / Vulkan / DX12]
    G --> C[CPU reference]
    M --> I[imgproc: homography, warp, contours, phase correlation, features]
```

| Crate | Holds | Depends on (besides `image`) |
|---|---|---|
| `oxipix-core` | `luma` (BT.601), row bands (`rows`, hidden) | `rayon` (`parallel`) |
| `oxipix-imgproc` | kernels | core, `wide`; `zaft`, `num-complex` (its `fft` feature) |
| `oxipix-vectorize` | tracing | core, imgproc |
| `oxipix-gpu` | wgpu path and CPU reference | `wgpu`, `pollster`, `bytemuck`, `thiserror`; imgproc (its `imgproc` feature) |
| `oxipix-mosaic` | registration, unwarp, stitch | core, imgproc, `thiserror`; gpu (its `gpu` feature) |
| `oxipix` | facade only | the crates its features select |

The table is also the publish order, from top to bottom. All crates share one version
(`[workspace.package]`, `shared-version` in `release.toml`); internal dependencies carry both a path and a version.

| Facade feature | Default | Module | Enables |
|---|---|---|---|
| `imgproc` | yes | `oxipix::imgproc` | `oxipix-imgproc`; `gpu_undistort` when `gpu` is on |
| `mosaic` | yes | `oxipix::mosaic` | `imgproc`, `oxipix-mosaic` |
| `vectorize` | yes | `oxipix::vectorize` | `oxipix-vectorize` (which builds `oxipix-imgproc`) |
| `gpu` | no | `oxipix::gpu` | `oxipix-gpu`, and the GPU warp in `mosaic` |
| `parallel` | no | | `imgproc`, rayon row bands |
| `fft` | yes | | `imgproc`; `match_template`, `phase_correlate` and `estimate_orthogonal_drift_ecc` |

`oxipix::mosaic::luma` re-exports `oxipix_core::luma` so the public paths stay stable;
`tests/public_paths.rs` compiles every facade path. Calls across crates are either generic (instantiated in the caller)
or `#[inline]` where they sit in a per-pixel loop.

## 2. The GPU path

- **One process-wide context.** `GpuContext::global()` creates the wgpu device on first use and compiles both
  compute pipelines (3x3 convolution, perspective warp) once, stored in a `OnceLock<Option<GpuContext>>`. It returns
  `None` when no adapter exists.
- **Automatic CPU fallback.** `GpuImageExt` (implemented for `ImageBuffer<Rgba<u8>, _>`) tries the GPU and falls back to
  [`gpu::cpu`] when there is no adapter or the GPU call returns a `GpuError`. Callers never branch. `GpuError`
  surfaces only if you call `GpuContext` directly.
- **The CPU module is the specification.** `gpu::cpu::convolve3x3` and `gpu::cpu::warp_perspective` define the
  semantics the WGSL kernels must match: truncating quantisation, clamp-to-edge convolution, white for samples outside
  the source. `gpu` unit tests compare the two.
- **Chains.** `GpuContext::chain` records several `GpuOp`s on a resident `GpuImage` into one submission. Each
  operation declares its output size and layout, supplies one compute pass and has a CPU twin (`GpuOp::run_cpu`).
- **Transfer cost is real.** Every call uploads the image and reads the result back. Small images are faster on the
  CPU; see [benchmark methodology](04_BENCHMARK_METHODOLOGY.md).

## 3. The mosaic module

| Concern | Public items | Notes |
|---|---|---|
| Brightness | `rgb_to_luma_u8`, `rgba_to_luma_vec`, `map_rgb_channels`, `map_rgb_planes`, `map_rgba_channels` | BT.601 weights. Registration deliberately uses the plain channel mean instead; see §5. |
| Overlap search | `detect_strip_overlap_zmad`, `OverlapAxis` | Zero-mean absolute difference over a sparse sample grid (about 15 depths, every third cross position). Integers rank the overlaps; the `f64` score is computed for the best ones only. |
| Overlap with proof | `find_strip_overlap`, `StripOverlap`, `OverlapRefusal` | The normalised correlation of OpenCV's `TM_CCOEFF_NORMED` (`templmatch.cpp`) on pictures without their broad shapes: every overlap and drift on reduced strips, the best ones followed to full size. It refuses blank strips, strips that are not alike and strips that fit at several places. |
| Drift | `estimate_orthogonal_drift_ecc` | Phase correlation ([`imgproc::phase`](../crates/oxipix-imgproc/src/geometry/phase.rs)) of a centred window of the overlap strips, at most 512 x 128 pixels. The name is historical. |
| Unwarp | `unwarp_quad_rgba`, `auto_dewarp_dominant_quad` | Axis-aligned quads are a plain copy of rows; otherwise a homography (`imgproc::warp::homography`) and either the single-pass GPU warp or the single-pass CPU `warp_perspective`. The page is the largest outer contour (`imgproc::contours`) of an Otsu mask. |
| Features | `features::fast`, `fast9`, `suppress_non_max`, `strongest`, `brief` | `fast` reproduces `cv::FAST` (`TYPE_9_16`) exactly (corners, scores, order); `suppress_non_max` keeps a corner only if strictly above all 8 neighbours. Timings vs OpenCV are indicative (measured under load); the ADR-0006 gate is undecided. |
| Stitch | `stitch_pair_vertical`, `stitch_pair_horizontal`, `stitch_frames_feathered` | Pairwise cross-fade and the multi-frame distance-to-edge feather are oxipix's own; pixels of a single section or frame are copied. `stitch_panorama` proposes similarities from ORB matches of reduced frames (RANSAC), refines each to a homography by block correlation, surveys all of the shared part from both frames in 16-pixel squares (frames of 7.7 megapixels or more are first reduced to 3 or more; print is what neighbouring pixels deviate together, more than in blank paper near by and, in the pixels as they were taken, not much less than each on its own; so noise may differ from place to place), refuses a map with more than three differing squares side by side, one that rests on too small a part or one that another offset equals, and blends the warped frames. |

## 4. The vectorize module

`vectorize_rgba_to_svg` converts to luma, picks a threshold with `otsu_threshold`, samples a boolean grid every
`grid_step` pixels (a pixel is set when its luma is `<=` the threshold), follows the borders of the ink with
`imgproc::contours::find_contours` (holes too), simplifies each one with `approx_closed_polygon` and returns a
`VectorizedGraphic` that serialises with `to_svg_string`. Contours and polygons are those of OpenCV; the
[crate's README](../crates/oxipix-vectorize/README.md) says what is not. `approx_closed_polygon` is separate from
`imgproc::contours::approx_poly_dp`, whose polygons differ from OpenCV's.

## 5. Behaviours to know about

These are properties of the current implementation, recorded so they are not mistaken for bugs or silently changed:

1. **GPU and CPU warps differ at the border.** With `gpu` on, `unwarp_quad_rgba` fills pixels that map outside the
   source with white; the CPU warp leaves them transparent black.
2. **Two brightness definitions.** `rgb_to_luma_u8` uses BT.601 weights. Registration (`detect_strip_overlap_zmad`,
   `estimate_orthogonal_drift_ecc`) uses the integer mean of the three channels. Changing it would change the
   overlap search results of downstream users, so it is pinned by the characterization tests.
3. **Drift and page detection used to be broken, and no longer are.** `oximedia-cv`'s ECC returned about -0.001 px for
   shifts of 1 to 3 px (so `estimate_orthogonal_drift_ecc` always gave 0, OXI-81), and its `ContourFinder` reported a
   filled rectangle as nested rings (so a solid page gave no candidate, OXI-82). Both now come from `imgproc`
   (`phase_correlate`, `find_contours`), with regression tests on known shifts and on filled and outlined pages of
   both polarities. `auto_dewarp_dominant_quad` still crops to the contour's bounding box; it does not estimate a
   perspective quad (RM-QUAD).

## 6. Module and file layout

```text
src/lib.rs             facade: re-exports
crates/
  oxipix-core/src/     luma, rows, testing
  oxipix-imgproc/src/  {color,detect,filter,geometry,generated}/, fft
  oxipix-gpu/src/      context, cpu, ext, shaders
  oxipix-mosaic/src/   registration, perspective, stitch, panorama, luma, error, simd/
  oxipix-vectorize/src/ contour, polygon
tests/                 facade paths and golden hashes (characterization*.rs)
benches/, examples/    run against the facade
```

Every production file is under 500 lines, every function under cyclomatic 10 and cognitive 15 — see
[quality gates](02_QUALITY_GATES.md).
