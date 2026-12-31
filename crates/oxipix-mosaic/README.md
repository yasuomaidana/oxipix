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
| `find_strip_overlap`, `StripOverlap`, `OverlapRefusal` | strip registration that says how sure it is, or why two strips do not belong together |
| `stitch_pair_vertical`, `stitch_pair_horizontal`, `stitch_frames_feathered` | stitching at known offsets |
| `stitch_panorama` | feature-based panorama (roughly the job of `cv::Stitcher`, much simpler) |
| `rgb_to_luma_u8`, `rgba_to_luma_vec`, `map_rgb_channels`, `map_rgb_planes`, `map_rgba_channels`, `MosaicError` | helpers |

Behaviours to know about are listed under [known limitations](https://github.com/yasuomaidana/oxipix#known-limitations).

## Measured against OpenCV

No `mosaic` function has been measured on its own. The closest row is the CPU kernel under `unwarp_quad_rgba`
(2026-12-05, Apple M3, OpenCV 5.1.0, **indicative**: load average 4 to 19), a 640x480 RGB four-point perspective warp:

| | oxipix `warp_perspective` | OpenCV `warpPerspective` | ratio (above 1: oxipix slower) |
|---|---:|---:|---:|
| 1 thread (ms) | 0.884 | 0.586 | 1.51 |
| all threads (ms) | 0.277 | 0.152 | 1.82 |

`unwarp_quad_rgba` works on RGBA and adds its own set-up, so do not read this as its time. Method: [root README](https://github.com/yasuomaidana/oxipix#readme).

Licensed under MIT OR Apache-2.0, at your option.
