# oxipix-gpu

Optional wgpu acceleration for `image` buffers: 3x3 convolution, perspective warp and undistortion, with a CPU
fallback.

Also available as `oxipix::gpu` through the [`oxipix`](https://crates.io/crates/oxipix) crate (feature `gpu`).

| Feature | Default | Effect |
|---|---|---|
| `imgproc` | no | Adds `GpuImageExt::gpu_undistort` |

## Shader implementation

The WGSL sources are kept in `src/shaders/` and embedded by `src/shaders.rs`; they are included in
the published crate. Each shader uses 16×16 compute workgroups and packed RGBA pixels. Convolution
clamps edge coordinates and preserves alpha; perspective warp uses bilinear sampling with a white
background outside the image; undistortion uses bilinear sampling with transparent black outside it.

The dispatch and uniform layouts in `src/context.rs` must match the bindings and structures in the
corresponding WGSL files. Update both sides together when changing a shader interface.

Licensed under MIT OR Apache-2.0, at your option.
