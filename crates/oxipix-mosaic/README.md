# oxipix-mosaic

2D registration, strip overlap detection, perspective unwarping and mosaic stitching on `image` buffers.

Also available as `oxipix::mosaic` through the [`oxipix`](https://crates.io/crates/oxipix) crate.

| Feature | Default | Effect |
|---|---|---|
| `gpu` | no | `unwarp_quad_rgba` warps through `oxipix-gpu` |
| `parallel` | no | Heavy loops run on the rayon pool |

Licensed under MIT OR Apache-2.0, at your option.
