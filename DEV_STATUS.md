# oxipix development status

## Direction (2026-12)

oxipix is a workspace of pure-Rust OpenCV-style image processing kernels on `image` buffers (`oxipix-imgproc`), with
`oxipix-gpu`, `oxipix-mosaic`, `oxipix-vectorize` and `oxipix-core` behind the `oxipix` facade
([ADR-0007](docs/adr/0007-workspace-split.md)). It does not replace `image` or `rxing`. OpenCV parity is a goal that is
not reached; its scope and speed gate ([ADR-0005](docs/adr/0005-opencv-parity-scope.md),
[ADR-0006](docs/adr/0006-adoption-gate.md)) are still proposed.

## Done

- [x] Single crate; the seven `oxipix-*` workspace crates and the compat facades are removed.
- [x] `gpu`: persistent wgpu context, both kernels dispatched, CPU fallback, parity tests, benchmark.
- [x] `mosaic` and `vectorize` moved in from docula (`cv-mosaic`, `cv-vectorize`) and given tests.
- [x] Fixed: vectorize used `val < otsu` and produced no paths for pure black-on-white input (Otsu returns 0); now `<=`.
- [x] docula depends on real `image` and on oxipix (`mosaic`, `vectorize`).
- [x] Quality gates in CI: zero duplication, cyclomatic 10 / cognitive 15, 500 lines per file, 100% line coverage,
      feature matrix, MSRV, rustdoc, cargo-deny, package dry run ([`docs/02_QUALITY_GATES.md`](docs/02_QUALITY_GATES.md)).
- [x] Behaviour of every public `mosaic` and `vectorize` function pinned by golden-output tests; duplication and
      complexity refactors verified against them.
- [x] README, architecture, roadmap, benchmark methodology and ADRs rewritten for the single crate.

## Next

- [ ] **Release 0.1.0 to crates.io** (see [`docs/03_ROADMAP.md`](docs/03_ROADMAP.md) §2): confirm the crate name is free,
      docula CI green on the release candidate, then publish and tag.
- [ ] docula switches from its path dependency to `oxipix = "0.1"` after the release.
- [ ] Fork `image` and `rxing` topics, each gated on a benchmark win ([`docs/FORKS.md`](docs/FORKS.md)).
- [ ] OpenCV-style documentation site and the comparison with the `opencv` crate
      ([`docs/plans/OPENCV_STYLE_DOCS_PLAN.md`](docs/plans/OPENCV_STYLE_DOCS_PLAN.md)).
- [ ] Open work items RM-ECC, RM-QUAD, RM-ENHANCE, RM-WARP and the planned `layout` feature
      ([`docs/03_ROADMAP.md`](docs/03_ROADMAP.md)).

## Known limitations

The current list is in the [README](README.md#known-limitations).
