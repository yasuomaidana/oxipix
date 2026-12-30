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

No `mosaic` function has been measured on its own. The CPU kernel under `unwarp_quad_rgba` is
`imgproc::warp::warp_perspective`; its measured ratios against `cv::warpPerspective` on three platforms are the
`warp_perspective` row of the table in the
[root README](https://github.com/yasuomaidana/oxipix#performance-against-opencv). `unwarp_quad_rgba` adds its own
set-up, so do not read that row as its time.

Licensed under MIT OR Apache-2.0, at your option.
