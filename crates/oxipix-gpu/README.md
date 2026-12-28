# oxipix-gpu

Optional wgpu (Metal, Vulkan, DX12) acceleration for RGBA8 [`image`](https://crates.io/crates/image) buffers: 3x3
convolution, perspective warp and lens undistortion, with a CPU fallback. Part of [oxipix](https://github.com/yasuomaidana/oxipix#readme), where it is
`oxipix::gpu` (feature `gpu`). The published `oxipix` 0.1.0 has the filter and warp only.

Not on crates.io yet. Until the next release use `main` (pin a `rev`), or the facade
[`oxipix`](https://github.com/yasuomaidana/oxipix#install):

```toml
[dependencies]
oxipix-gpu = { git = "https://github.com/yasuomaidana/oxipix", rev = "95f1727" }
image = "0.25"
```

`GpuImage` keeps an 8-bit grey or RGBA picture in GPU memory, and buffers are pooled per `GpuContext`. In the
browser, use `GpuContext::new_async` and `GpuImage::download_async`.

## Chains

`GpuContext::chain` runs operations one after the other on a resident image in one submission, so upload and readback
are paid once. `run` returns the last result and `run_keep_all` every intermediate (for example the levels of a
pyramid). Operations are `Convolve3x3`, `WarpPerspective` and, with `imgproc`, `Undistort`, `WarpAffine`, `WarpHomography` and `Remap` (all RGBA only), `ResizeExact` (grey only,
`INTER_LINEAR_EXACT`), `MedianBlur3x3` and `MedianBlur5x5` (grey or RGBA), `Canny` (grey only, hysteresis included), `GaussianBlur` (grey and RGBA), `Filter2d` (grey and RGBA, kernels with an integer form), `Laplacian`
(grey only, the `normalize_abs` or `scale_abs` picture of the CPU), `Sobel` (grey only, the `scale_abs` or `normalize_abs` picture of `gradient::sobel_x` or `sobel_y`; the signed response does not stay on the device), `Threshold` (grey only, a fixed level or Otsu's,
found on the device), `DistanceColumns` and `DistanceRows` (the exact Euclidean distance transform of a grey mask,
appended together by `then_distance_transform`), `ConvertScale` (grey and RGBA, `alpha * x + beta` on every byte), `EqualizeHist` (grey only), `Clahe` (grey only, byte-equal to the CPU on Metal), `InRangeHsv` (RGBA in, grey mask out: the HSV range test, byte-equal to the CPU), `Erode`, `Dilate`, `TopHat`, `BlackHat` and `Gradient` (grey only, rectangular window) and, on native targets, `AddWeighted` (grey and RGBA, `alpha * x + beta * y + gamma` with a second resident picture).
`WarpAffine` and `WarpHomography` equal `oxipix_imgproc::warp::warp_affine` and `warp_perspective` on every byte (checked on Metal) and are black outside the source, unlike `WarpPerspective`, which is white there. `Remap` equals `oxipix_imgproc::warp::remap`; it uploads its map on every run.
`Bilateral` (with `imgproc`) takes grey or RGBA pictures; its bytes are within one of the CPU.
Each has a CPU twin, `GpuOp::run_cpu`. An image of another context is `GpuError::ForeignImage`.

```rust
use oxipix_gpu::{Convolve3x3, GpuContext, WarpPerspective};

# fn main() -> Result<(), oxipix_gpu::GpuError> {
let Some(ctx) = GpuContext::global() else { return Ok(()) };
let page = image::RgbaImage::new(64, 48);
let identity = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
let levels = ctx
    .chain()
    .then(Convolve3x3 { kernel: identity })
    .then(WarpPerspective { inv_h: identity, width: 32, height: 24 })
    .run_keep_all(&ctx.upload(&page)?)?;
assert_eq!(levels.len(), 2);
# Ok(())
# }
```

| Feature | Default | Effect |
|---|---|---|
| `imgproc` | no | Adds `GpuImageExt::gpu_undistort` and the `Undistort`, `ResizeExact`, median, `WarpAffine`, `WarpHomography`, `Remap`, `GaussianBlur`, `Filter2d`, `Canny`, `Laplacian`, `Sobel`, `ConvertScale`, `EqualizeHist`, `Clahe`, `InRangeHsv`, `Bilateral`, `Threshold`, `AddWeighted`, `Erode`, `Dilate`, `TopHat`, `BlackHat` and `Gradient` operations and the distance operations |

## Hough lines on the device

`hough_lines` takes a resident grey edge picture, for example the result of a chain that ends in `Canny`. The device
counts the votes and picks the peaks; only the list of lines comes back. It equals `hough::hough_lines` of
`oxipix-imgproc`, bit for bit and in the same order. Its result is a list, so it ends a chain and is not a `GpuOp`.

## Hough circles on the device

`hough_circles` takes a resident grey picture. The device runs the Canny edges (a `GaussianBlur::new(1.4)` and a `Canny`),
a blur of sigma 2 for the gradient directions, the votes, the candidate centres and the radius of each; only the
candidates come back, and the processor keeps the strongest ones that are `min_distance` apart. It equals
`hough::hough_circles` of `oxipix-imgproc` on the pictures of its tests, circle for circle and in the same order. Its result is a list, so
it ends a chain and is not a `GpuOp`. Radii up to 509 are supported.

## ORB on the device

`orb::detect_and_compute` takes a resident grey picture, so it can end a chain with one upload. The device builds the
pyramid, finds the FAST corners with their integer sums and samples the descriptors; the processor ranks and
orients the corners. Only the corners and the descriptors come back. The result equals `oxipix_imgproc::orb`, which
equals OpenCV 5.1.0 on its three reference platforms: the shader does integer work, and for the descriptor's float
blur it falls back to exact integer arithmetic wherever a backend's rounding could matter. Checked on Metal; other
backends are not tested here. Whether it is faster than the CPU depends on the device and the picture and has not
been measured.

## Structural similarity on the device

`ssim` takes two resident grey pictures and returns one number, so it ends a chain like ORB does. Only one sum for
each column and block of 64 rows comes back. The device computes in `f32`: the value is within 1e-4 of
`oxipix_imgproc::quality::ssim`, not bit equal.

## Shader implementation

The WGSL sources are kept in `src/shaders/` and embedded by `src/shaders.rs`; they are included in
the published crate. Each shader uses 16×16 compute workgroups and packed RGBA pixels. Convolution
clamps edge coordinates and preserves alpha; perspective warp uses bilinear sampling with a white
background outside the image; undistortion uses bilinear sampling with transparent black outside it.

The dispatch in `src/context.rs` and the uniform layouts in `src/op.rs` must match the bindings and structures in the
corresponding WGSL files. Update both sides together when changing a shader interface.

## Example

```rust
use oxipix_gpu::GpuImageExt;

let page = image::RgbaImage::from_pixel(32, 32, image::Rgba([10, 20, 30, 255]));
let sharpened = page.gpu_laplacian_sharpen(0.5);
assert_eq!(sharpened.dimensions(), (32, 32));
```

## Exports

| oxipix | What it does |
|---|---|
| `GpuImageExt::{gpu_filter3x3, gpu_blur3x3, gpu_laplacian_sharpen}` | 3x3 convolution |
| `GpuImageExt::gpu_warp_perspective` | bilinear perspective warp, white outside the source |
| `GpuImageExt::gpu_undistort` (with `imgproc`) | lens undistortion |
| `GpuContext::{global, new, new_async, adapter_name, convolve3x3, warp_perspective, undistort}`, `GpuError` | direct access |
| `GpuContext::{upload, create_image}`, `GpuImage`, `GpuChannels`, `GpuPixel` | images resident in GPU memory |
| `GpuContext::chain`, `GpuChain::{then, run, run_keep_all}` | chains of operations in one submission |
| `hough_lines` (with `imgproc`) | `hough::hough_lines` of a resident grey edge picture, equal to the CPU |
| `hough_circles` (with `imgproc`) | `hough::hough_circles` of a resident grey picture, equal to the CPU |
| `GpuChain::then_distance_transform`, `DistanceColumns`, `DistanceRows`, `distance_values` (with `imgproc`) | the exact Euclidean distance transform, equal to the CPU |
| `orb::detect_and_compute` (with `imgproc`) | `cv::ORB::detectAndCompute` on a resident grey picture, equal to the CPU |
| `ssim`, `ssim_async` (with `imgproc`) | SSIM of two resident grey pictures, within 1e-4 of the CPU |
| `GpuOp`, `Convolve3x3`, `WarpPerspective`, `Undistort`, `ResizeExact`, `MedianBlur3x3`, `MedianBlur5x5`, `WarpAffine`, `WarpHomography`, `Remap`, `GaussianBlur`, `Filter2d`, `Canny`, `Laplacian`, `Sobel`, `ConvertScale`, `EqualizeHist`, `Clahe`, `InRangeHsv`, `Bilateral`, `Threshold`, `AddWeighted`, `Erode`, `Dilate`, `TopHat`, `BlackHat` and `Gradient` (with `imgproc`) | the operations and their CPU twins |
| `GpuContext::{pool_stats, clear_pool}`, `PoolStats` | the buffer pool |
| `cpu::{convolve3x3, warp_perspective}` | single-threaded CPU reference and fallback |
| `shaders` | the WGSL sources |

wgpu runs on Metal, Vulkan or DX12; these are not OpenCV's CUDA or OpenCL modules.

Each `GpuImageExt` call uploads and reads back once. The fallback is the single-threaded `cpu` reference.

## Measured

Measured 2026-12-02 on an Apple M3 (Metal, unified memory) at load average 9.4 to 7.2, RGBA 3x3 filter, milliseconds
including upload and readback. It compares oxipix with itself, not with OpenCV.

| Operations in the chain | 640x480: CPU all threads / GPU | 1920x1080 | 3840x2160 |
|---|---:|---:|---:|
| 1 | 0.35 / 0.87 | 2.26 / 3.21 | 9.26 / 15.53 |
| 4 | 1.33 / 1.14 | 8.79 / 7.37 | 31.88 / 21.09 |
| 16 | 5.74 / 2.50 | 34.86 / 12.96 | 138.40 / 52.03 |

For one operation the threaded CPU kernel wins; the GPU pays off for long chains. These figures were taken with the
experimental predecessor of `GpuChain` and have not been measured again: each `GpuImageExt` call uploads and reads back on its own, and calling
the GPU once per operation never beat the threads. The warp figures of that study predate the current CPU warp kernel
and are not repeated here. Details:
[`07_GPU_CHAINS.md`](https://github.com/yasuomaidana/oxipix/blob/main/docs/research/opencv-parity/07_GPU_CHAINS.md).

None of these operations has a measured comparison with OpenCV on the GPU.

Licensed under MIT OR Apache-2.0, at your option.
