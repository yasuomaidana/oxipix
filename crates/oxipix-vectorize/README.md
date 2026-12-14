# oxipix-vectorize

Raster-to-vector tracing on `image` buffers: Otsu thresholding, Moore-neighbour contours, Ramer-Douglas-Peucker
simplification and SVG output. Part of [oxipix](https://github.com/yasuomaidana/oxipix#readme), where it is `oxipix::vectorize`.

Not on crates.io yet. Until the next release use `main` (pin a `rev`), or the facade
[`oxipix`](https://github.com/yasuomaidana/oxipix#install):

```toml
[dependencies]
oxipix-vectorize = { git = "https://github.com/yasuomaidana/oxipix", rev = "95f1727" }
image = "0.25"
```

## Example

```rust
use image::{Rgba, RgbaImage};
use oxipix_vectorize::{VectorizeConfig, vectorize_rgba_to_svg};

let scan = RgbaImage::from_fn(32, 32, |x, y| {
    let ink = (8..24).contains(&x) && (8..24).contains(&y);
    Rgba(if ink { [0, 0, 0, 255] } else { [255, 255, 255, 255] })
});
let graphic = vectorize_rgba_to_svg(&scan, VectorizeConfig { grid_step: 1.0, rdp_epsilon: 1.5 });
assert!(graphic.to_svg_string().starts_with("<svg"));
```

## Exports

| oxipix | What it does |
|---|---|
| `vectorize_rgba_to_svg`, `VectorizeConfig` | raster to SVG |
| `otsu_threshold`, `trace_moore_neighbor_contours` | binarise and trace |
| `simplify_rdp`, `perpendicular_distance` | Ramer-Douglas-Peucker simplification |
| `VectorizedGraphic`, `SvgVectorPath` | result types and SVG output |

The tracer stops a contour after 1000 steps.

## Measured against OpenCV

**Not measured.** There is no comparable OpenCV row for this crate: raster-to-SVG has no direct counterpart.

Licensed under MIT OR Apache-2.0, at your option.
