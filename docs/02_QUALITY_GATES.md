# 02 — Quality gates

Every gate runs in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml). The limits for the structural gates are
not in the workflow: they are read from [`.github/dendrite/directives.toml`](../.github/dendrite/directives.toml) and
`clippy.toml`, so changing a limit is a reviewed one-line change in one place.

| Gate | Limit | Enforced by | Run locally |
|---|---|---|---|
| Formatting | rustfmt defaults | `cargo fmt` | `cargo fmt --all --check` |
| Lints | `-D warnings`, cognitive complexity 15 | `cargo clippy` + `clippy.toml` | `cargo clippy --workspace --all-targets --all-features -- -D warnings -W clippy::cognitive_complexity` |
| File size | 500 production lines (warn at 450) | `loom-gate loc` | `loom-gate loc` |
| Duplication | 0% (5 lines / 45 tokens, tests included) | `loom-gate clones` | `loom-gate clones` |
| Complexity | cyclomatic 10, cognitive 15 per function | `loom-gate complexity` | `loom-gate complexity` |
| Structure | 12 files per directory; `README.md` and `CHANGELOG.md` per package | `loom-gate structure` | `loom-gate structure` |
| Test style | repeated tests become one `#[rstest]` table | `loom-gate rstest` | `loom-gate rstest` |
| Coverage | 100% of lines, default features | `cargo llvm-cov` | `cargo llvm-cov --workspace --exclude oxipix-gpu --fail-under-lines 100` |
| Features | each feature builds alone; all-features tests pass | `cargo hack`, `cargo test` | `cargo hack check --workspace --each-feature --no-dev-deps` |
| No FFT without `fft` | no `zaft`, `novtb`, `core_affinity` or `winapi` in the tree; tests pass | `cargo tree`, `cargo test` (CI job `features`) | `cargo test -p oxipix-imgproc -p oxipix-mosaic --no-default-features` |
| OpenCV comparison | `comparisons/opencv-gate` builds with every kernel family and finds planted faults | `cargo check`, `selfcheck.py` (CI job `features`) | `cargo check --locked --all-features --manifest-path comparisons/opencv-gate/Cargo.toml` |
| MSRV | `rust-version` in `Cargo.toml` (1.90), checked on Linux with `--locked` | CI job `msrv` | `cargo +1.90.0 check --workspace --all-features --locked --target x86_64-unknown-linux-gnu` |
| Documentation | rustdoc builds with `-D warnings` | CI job `docs` | `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps` |
| Supply chain | permissive licences, banned crates, advisories | `cargo deny` + `deny.toml` | `cargo deny check` |
| Packaging | `cargo publish --workspace --dry-run --locked` | CI job `package` | same |

`loom-gate` comes from [`dendrite-rag-rs`](https://github.com/yasuomaidana/dendrite-rag-rs) and is installed in CI at a
pinned commit (`LOOM_GATE_REV` in the workflow).

## How the numbers are kept honest

- **Behaviour is pinned, not assumed.** `tests/characterization.rs` hashes the output of every public `mosaic` and
  `vectorize` function on fixed inputs, and `tests/characterization_gpu_cpu.rs` does the same for the CPU kernels. The
  hashes were recorded on the code before the duplication and complexity refactors and re-verified against it, so the
  refactors are behaviour-preserving by construction. A failing test prints a paste-ready table.
- **Coverage is per binary.** llvm-cov's line summary counts a line as missed if any test binary that contains the
  function never executes it. A function exercised only by integration tests therefore also needs a unit test.
  Generic helpers with several instantiations hit the same effect: `map_channels` takes a `&mut dyn FnMut` so that
  there is exactly one instance.
- **GPU code is gated separately.** The default-feature coverage run leaves the `oxipix-gpu` crate out (`--exclude`). The CPU
  reference kernels are covered by `tests/characterization_gpu_cpu.rs` and the GPU kernels by the unit tests in
  `crates/oxipix-gpu/src/ext.rs`, which run in the `features` job and fall back to the CPU reference on machines without an adapter.

## Changing a limit

Edit `.github/dendrite/directives.toml` (or `clippy.toml`) and say why in the pull request. Do not add per-file
exclusions to get around a gate; split the function or file instead.

## Why the MSRV is 1.90

Two crates in `Cargo.lock` declare `rust-version = 1.90`, and no other declares more:

- `wide` 1.8, a direct dependency of `oxipix-imgproc`.
- `ordered-float` 5.5 (via `wgpu-hal` on non-macOS targets), for the `gpu` feature. 5.4 needs 1.63.

`nalgebra` 0.35 and `zaft` 0.3.23 declare 1.89. The job runs on Linux, because some dependencies are not compiled on
macOS, and with `--locked`, so a change of the lockfile that needs a newer Rust is caught here.

Lower the MSRV only when the job passes on the lower toolchain.
