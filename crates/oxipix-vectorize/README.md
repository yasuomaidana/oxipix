# oxipix-vectorize

Raster-to-vector tracing on `image` buffers: Otsu thresholding, the outlines of shapes and their holes, polygon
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
| `approx_closed_polygon` | simplification of a closed contour (`cv::approxPolyDP`) |
| `simplify_rdp`, `perpendicular_distance` | Ramer-Douglas-Peucker simplification of an open line |
| `VectorizedGraphic`, `SvgVectorPath` | result types and SVG output |

### What equals OpenCV

Compared with OpenCV 5.1.0 by `tests/opencv_golden.rs`:

- `trace_moore_neighbor_contours` gives the contours of `findContours` with `RETR_LIST` and `CHAIN_APPROX_NONE`, holes
  included: the same points from the same first point in the same direction. The list is in the opposite order (top to
  bottom), and the points are multiplied by the scale. The hierarchy is not returned. (The name is historical: it
  follows borders as Suzuki and Abe describe.)
- `approx_closed_polygon` gives the polygon of `approxPolyDP(contour, epsilon, true)`, point for point, for coordinates
  from 0 to 32767. With larger ones some polygons differ.
- `vectorize_rgba_to_svg` applies both to a grid of every `grid_step`-th pixel, with the tolerance `rdp_epsilon` in
  pixels of the picture.

Not equal, or without a counterpart:

- `vectorize_rgba_to_svg` leaves out polygons of fewer than three points: dots, and straight lines one cell wide.
- The brightness is `(299 R + 587 G + 114 B) / 1000` rounded down. `cvtColor` rounds to nearest, so a pixel can be one
  level brighter there, and a pixel close to the threshold can be ink on one side only.
- `otsu_threshold` can return another level than `threshold` with `THRESH_OTSU` where several levels separate the
  picture equally well. For a picture of one grey level it returns 128, OpenCV 0.
- `approx_closed_polygon` accepts every tolerance: negative ones and NaN count as 0. OpenCV raises an error for
  negative, NaN and infinite ones.
- `simplify_rdp` is the textbook algorithm for open lines. It is not `approxPolyDP`.

Holes are separate paths. Fill them with `fill-rule="evenodd"` to see them as holes; `to_svg_string` draws outlines only.

## Measured against OpenCV

Pages of text at 1240x1754, 2480x3508 and 4000x3000, against `cvtColor`, `threshold`, `findContours` and `approxPolyDP`
in OpenCV 5.1.0 (hosted opencv-gate run 52068383191, one and all threads): `vectorize_rgba_to_svg` takes 0.64 to 0.85
times OpenCV's time on Linux arm64, Linux x86_64 and macOS arm64.

Licensed under MIT OR Apache-2.0, at your option.
