# ADR-0006: The Adoption Gate: oxipix ships an operation only if it is not worse than OpenCV

- Status: Proposed
- Date: 2026-11-30 (amended the same day: 1.05 target, ladder, gap records)
- Amends: ADR-0005 (§ "dnn is delegated": thin inference adapters are now in scope, see below)

## Context

oxipix is meant to be a replacement for OpenCV in Rust, not a collection of "mostly fast" kernels. ADR-0005 accepted
that some kernels would trail OpenCV and be tracked as gaps. The first release candidate (0.2.0) shows the cost of that
stance: `unwarp_quad_rgba` is 1.5x and `phase_correlate` about 1.7 to 2x slower than OpenCV 5.1.0, the latter is not
multithreaded, and the new kernels have no WGPU path. A replacement cannot ship with known "slower than OpenCV" entries
in its README. Whether an upstream crate may be adopted instead of writing a kernel has the same answer: it must not
be worse than OpenCV either.

## Decision

1. **An operation ships only if it passes the gate.** For each operation, the ratio
   r = (oxipix median time) / (OpenCV 5.1.0 median time), both with a freshly allocated output, at small (256x256),
   medium (1080p) and large (4K or A4 at 300 dpi) pictures, in two modes:
   - one thread against `cv::setNumThreads(1)`;
   - all threads (`parallel`) against OpenCV's default threads.

   It passes when r <= 1.05 in all six cells, measured on an idle machine (load average under 10) from at least nine
   interleaved rounds (OpenCV, oxipix, OpenCV, ...), using the lower quartile of each side. Single-thread cells use CPU
   time, all-thread cells use wall time. A cell between 1.05 and 1.10 is re-run once. Numbers taken at a higher load
   are labelled indicative and never decide a release.
2. **Correctness.** Golden outputs against OpenCV, exact for integer operations and within a stated tolerance
   otherwise. A tolerance is part of the public documentation of the operation.
3. **Threads.** Every operation is multithread native behind `parallel` (a default feature from 0.2.0), with a test
   that forced-parallel equals forced-sequential. An operation that cannot be split carries a one-line rationale in the
   audit table of `docs/01_ARCHITECTURE.md` (for example contour tracing is sequential border following) and is still
   split where its stages allow.
4. **WGPU.** Per-pixel, stencil, warp and colour operations get a WGPU twin with a CPU fallback and a parity test,
   built on a resident `GpuImage` and a chain builder so that a chain pays upload and readback once. A GPU path must
   beat the oxipix CPU path in the regime its documentation states; it need not beat OpenCV's CPU. The caller chooses the
   backend; there is no hidden runtime switch (ADR-0005 §8).
5. **A failing operation is not exported from the stable API.** It stays behind a non-default `unstable` feature, out
   of the README and the rustdoc landing pages, and it blocks the release unless a Gap Record (item 8) has been
   accepted. No text of the form "slower than OpenCV" ships. Breaking the public API to meet the gate is allowed (the
   crate is 0.x): `*_into` variants, explicit borders, strided views and different generics are all fair game, and the
   CHANGELOG lists each break with its migration.
6. **Adoption of external crates** (kornia-rs, fast_image_resize, pic-scale, yuvutils-rs, imageproc, any FFT) goes
   through the same gate. The harness benchmarks every candidate backend; the winner is adopted if it passes; otherwise
   the operation is reimplemented, even though that is slower to develop. Explicit SIMD is allowed through a safe crate
   (for example `wide` or `pulp`) where autovectorization is not enough, decided per kernel by measurement.
7. **Inference adapters are in scope** (this amends ADR-0005, which delegated dnn entirely). oxipix owns the image side
   of AI pipelines (resize, colour conversion, letterbox, normalize, blob layout, NMS) and thin optional adapters
   (`infer-burn`, `infer-tract`, `infer-ort`, in the `oxipix-dnn` crate after the sub-crate split) that hand tensors to
   the framework. It does not write an inference engine. The adapters are gated like any operation: end-to-end latency
   on a reference model must not exceed the OpenCV plus ONNX Runtime baseline.

8. **The ladder.** An operation that fails climbs these rungs and stops at the first that passes: (1) autovectorizable
   safe Rust; (2) a safe SIMD crate (`wide`, `pulp`); (3) `core::arch` intrinsics in a small audited `simd/` module per
   kernel, with runtime feature detection on x86_64, NEON as the aarch64 baseline, a scalar fallback, a `// SAFETY:`
   comment on every unsafe block, `unsafe_op_in_unsafe_fn` denied, unsafe code only under `src/**/simd/` (a CI check
   enforces it), a safe public API, and a property test that the SIMD result equals the scalar reference exactly;
   (4) a **Gap Record**.
9. **Gap Records.** If rung 3 still loses, `docs/research/opencv-parity/gaps/<operation>.md` documents the failing
   cells and ratios, what each rung gave, and the technical reason Rust cannot match the C version, with evidence
   (for example hand-written assembly using an instruction or schedule intrinsics cannot express, a memory-bound loop
   at the bandwidth limit, a code-generation limit shown by the disassembly of both sides, or an algorithmic shortcut
   that changes results beyond the tolerance). The operation ships on the stable API only if the user accepts the
   record by amending this ADR.
10. **Clean-room analysis when stuck.** After one failed rung the author does the analysis step of ADR-0005 §10: read
    the OpenCV hot path (OpenCV 5.1 source in a scratch directory with `dendrite retro analyze`, `rank` and `search`,
    and `objdump -d` of the installed library for the real instruction mix), and write notes to
    `docs/research/opencv-parity/rea/<operation>.md`. A different session implements from the notes only, so oxipix
    stays MIT OR Apache-2.0.
11. **Measurement discipline.** Development runs in parallel worktrees; timing runs go through one queue
    (`scripts/bench-queue.sh`) so benchmarks never overlap and wait for load under 10.

## Alternatives considered

- **Keep tracking gaps (ADR-0005 as written).** Rejected: a replacement that ships known slower kernels is not one, and
  tracked gaps tend to stay.
- **Gate on one thread only.** Rejected: OpenCV is multithreaded by default, and a user compares the defaults.
- **Gate by geometric mean over operations.** Rejected: one very fast operation would hide a slow one that a pipeline
  needs.
- **Delegate to kornia-rs wholesale.** Rejected for operations where it loses to OpenCV; adopted per operation where it
  passes, by the same gate.

## Risks

- The gate can only be measured on machines we have; results on a discrete GPU or x86_64 may differ. Mitigation:
  required runs before any claim, and the gate reports the machine.
- Noisy shared machines hide small differences. Mitigation: the 5% and 2xMAD rule, CPU time for single-thread cells,
  and the load-average label.
- OpenCV's own speed moves (KleidiCV, new HAL). Mitigation: the harness pins OpenCV's version and records its build
  information with each run.

## Tooling

- The gate lives in `rust-cv-guide/comparisons/opencv` (it already prints both sides' parameters), extended with an
  all-threads column and a `cvg-tools perf-gate` command that exits non-zero on any failing cell.
- oxipix runs a manual and weekly CI job `perf-gate`, and the release checklist includes a green run on the reference
  machine (Apple M3, load average under 10). An x86_64 AVX2 run and a discrete-GPU run are required before any
  cross-platform or GPU claim.
- A pull request that adds or changes an operation records its gate cells in the description. Numbers taken at a load
  average above 10 are labelled indicative and are never the basis of a release.

## Consequences

- 0.2.0 is blocked by the warp and phase-correlation work (OXI-119, OXI-120), by threads for every kernel (OXI-115) and
  by the gate tooling (OXI-118). `main` stays releasable-in-progress: merging is allowed, publishing is not.
- Development is slower where an upstream crate loses to OpenCV: we write the kernel.
- Some operations will be hidden behind `unstable` for a while instead of shipping at 1.5x. That is intended.
- ADR-0005's phase list and `docs/03_ROADMAP.md` are updated to reference this gate.
