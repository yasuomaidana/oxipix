# oxipix-mosaic

2D registration, strip overlap detection, perspective unwarping and mosaic stitching on `image` buffers, built on
`oxipix-imgproc`. Part of [oxipix](https://github.com/yasuomaidana/oxipix#readme), where it is `oxipix::mosaic`. The published `oxipix` 0.1.0 has an older
`mosaic` without `stitch_panorama`.

Not on crates.io yet. Until the next release use `main` (pin a `rev`), or the facade
[`oxipix`](https://github.com/yasuomaidana/oxipix#install):

```toml
[dependencies]
oxipix-mosaic = { git = "https://github.com/yasuomaidana/oxipix", rev = "95f1727" }
image = "0.25"
```

| Feature | Default | Effect |
|---|---|---|
| `gpu` | no | `unwarp_quad_rgba` warps through `oxipix-gpu` |
| `fft` | yes | `estimate_orthogonal_drift_ecc`, which needs the Fourier transform of `oxipix-imgproc`. Without it the function is absent; nothing else here uses a transform |
| `parallel` | no | Threaded `imgproc` kernels, cropping, overlap search and stitching |

## Example

```rust
use image::{Rgba, RgbaImage};
use oxipix_mosaic::stitch_pair_vertical;

let top = RgbaImage::from_pixel(40, 30, Rgba([200, 200, 200, 255]));
let page = stitch_pair_vertical(&top, &top, 10)?;
assert_eq!(page.dimensions(), (40, 50));
# Ok::<(), oxipix_mosaic::MosaicError>(())
```

## Exports

| oxipix | What it does |
|---|---|
| `unwarp_quad_rgba` | straighten a quadrilateral into a rectangle |
| `auto_dewarp_dominant_quad` | crop to the bounding box of the dominant page |
| `detect_strip_overlap_zmad`, `estimate_orthogonal_drift_ecc`, `OverlapAxis` | strip registration |
| `stitch_pair_vertical`, `stitch_pair_horizontal`, `stitch_frames_feathered` | stitching at known offsets |
| `stitch_panorama` | feature-based panorama (roughly the job of `cv::Stitcher`, much simpler) |
| `rgb_to_luma_u8`, `rgba_to_luma_vec`, `map_rgb_channels`, `map_rgb_planes`, `map_rgba_channels`, `MosaicError` | helpers |

Behaviours to know about are listed under [known limitations](https://github.com/yasuomaidana/oxipix#known-limitations).

## Measured against OpenCV

The numbers of this section are generated, not typed. `comparisons/opencv-gate/table.py` computes them from the stored
results of one run of the [`opencv-gate` workflow](https://github.com/yasuomaidana/oxipix/blob/main/comparisons/README.md) on GitHub-hosted runners, and CI fails
when the text between the two markers below differs from those results. The caption names the run, the commit, the
processors, the OpenCV version, the day and the load.

The table has the kernels that measure a function of this crate, on A4 pages at 150 and 300 dpi and on a 12 MP photo:
`page_crop` and `page_unwarp` (`unwarp_quad_rgba`), `page_dewarp` (`auto_dewarp_dominant_quad`), `page_planes`
(`map_rgb_channels`), `page_overlap` and `page_drift` (strip registration), `page_stitch_*` (stitching at known
offsets) and `page_panorama*` (`stitch_panorama`). The
[harness README](https://github.com/yasuomaidana/oxipix/blob/main/comparisons/opencv-gate/README.md#pages) has the OpenCV pipeline of each.

A ratio is oxipix time divided by OpenCV time (below 1 oxipix is faster), **1T** with one thread and **all** with all
threads; the number printed is the worst over the picture sizes. A cell passes at 1.05 or below. **Bold** is a miss:
above 1.05, and not at or below it when measured again. `?` is unconfirmed: above 1.05 once and at or below it the
second time, which is neither a pass nor a miss. `≈` means that OpenCV's side is the nearest pipeline of several calls,
not one function. **Output** compares whole outputs against a rule per kernel; `—` is a kernel without one. The full
legend, the method and its limits are in the
[root README](https://github.com/yasuomaidana/oxipix#performance-against-opencv), and every cell with both times in
[`main.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/research/opencv-parity/results/gate/main.md).

<!-- opencv-gate:mosaic:begin -->
<!-- opencv-gate:mosaic:end -->

Licensed under MIT OR Apache-2.0, at your option.
