# oxipix-gpu

Optional wgpu acceleration for `image` buffers: 3x3 convolution, perspective warp and undistortion, with a CPU
fallback.

Also available as `oxipix::gpu` through the [`oxipix`](https://crates.io/crates/oxipix) crate (feature `gpu`).

| Feature | Default | Effect |
|---|---|---|
| `imgproc` | no | Adds `GpuImageExt::gpu_undistort` |

Licensed under MIT OR Apache-2.0, at your option.
