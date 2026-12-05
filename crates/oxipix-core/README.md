# oxipix-core

Building blocks shared by the oxipix crates: BT.601 luminance (`luma`) and the row bands behind the `parallel`
feature.

Applications normally do not depend on this crate. Its hidden modules carry no stability promise.

| Feature | Default | Effect |
|---|---|---|
| `parallel` | no | Row bands run on the rayon pool |
| `test-hooks` | no | Fixtures for the tests of the oxipix crates |

Licensed under MIT OR Apache-2.0, at your option.
