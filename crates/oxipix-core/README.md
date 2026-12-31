# oxipix-core

Building blocks shared by the oxipix crates: BT.601 luminance (`luma`), the row bands behind the `parallel` feature,
and the pixel density of image files (`density`). Applications normally depend on [oxipix](https://github.com/yasuomaidana/oxipix#readme) instead.

```toml
[dependencies]
oxipix-core = "0.3"
image = "0.25"
```

| Feature | Default | Effect |
|---|---|---|
| `parallel` | no | Row bands run on the rayon pool |
| `test-hooks` | no | Fixtures for the tests of the oxipix crates |

## Exports

`luma::rgb_to_luma_u8` and `luma::rgba_to_luma_vec`; `density::{read_density, encode_with_density, set_density}` with
their types. The hidden `rows` and `testing` modules carry no stability
promise.

## Example

```rust
use oxipix_core::luma::rgb_to_luma_u8;

assert_eq!(rgb_to_luma_u8(255, 255, 255), 255);
```

## Measured against OpenCV

**Not measured.**

Licensed under MIT OR Apache-2.0, at your option.
