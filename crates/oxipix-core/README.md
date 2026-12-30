# oxipix-core

Building blocks shared by the oxipix crates: BT.601 luminance (`luma`) and the row bands behind the `parallel`
feature. Applications normally depend on [oxipix](https://github.com/yasuomaidana/oxipix#readme) instead.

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

`luma::rgb_to_luma_u8` and `luma::rgba_to_luma_vec`. The hidden `rows` and `testing` modules carry no stability
promise.

## Example

```rust
use oxipix_core::luma::rgb_to_luma_u8;

assert_eq!(rgb_to_luma_u8(255, 255, 255), 255);
```

## Measured against OpenCV

**Not measured.**

Licensed under MIT OR Apache-2.0, at your option.
