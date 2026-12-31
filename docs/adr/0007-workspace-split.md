# ADR-0007: Split into a workspace now, behind the `oxipix` facade

- Status: Accepted
- Date: 2026-12-05
- Amends: ADR-0001 (one crate), ADR-0005 (staged split)

## Context

ADR-0005 and [04 §3](../research/opencv-parity/04_ARCHITECTURE.md) stage the split: `oxipix-macros` first, then
`oxipix-core`, then the modules, each step waiting for a trigger. No trigger has fired. Splitting is cheapest before
0.2.0 is released, while only 0.1.0 (without `imgproc`) is published, and the user chose to do it now (OXI-116).

## Decision

- Go to stage 3 directly with the modules that exist: `oxipix-core`, `oxipix-imgproc`, `oxipix-gpu`,
  `oxipix-mosaic`, `oxipix-vectorize`, behind the `oxipix` facade. `oxipix-macros`, `oxipix-photo` and `oxipix-video`
  are created only when their code exists.
- Lockstep versions. Publish order: core, imgproc, vectorize, gpu, mosaic, facade.
- `oxipix-core` holds only what exists and is shared: `luma` and the row bands. `View`, `Border`, `Stripe` and a shared
  Otsu stay future work.
- Unlike 04 §3, `mosaic` depends on `imgproc` (it has used its kernels since OXI-100), and `gpu` needs `core` for
  nothing yet, so it does not depend on it.
- Since OXI-212 `vectorize` depends on `imgproc` too, for its border following and histogram. The publish order allows it.

## Alternatives considered

- **Wait for the triggers.** Rejected by the user: splitting after 0.2.0 would move code that has been published.

## Risks

- Items that were `pub(crate)` and are now needed across crates are `#[doc(hidden)] pub`; they are not API.
- Items re-exported from another crate may be invisible to API tools that read one crate's rustdoc.

## Consequences

- Six crates to publish, each with a README and a CHANGELOG.

## Amendment (OXI-199)

`oxipix-core` also holds `density`, which is not shared by the other crates: it reads and writes the pixel density of
PNG and JPEG files. It is no kernel, so it does not belong in `oxipix-imgproc`, and it is too small for a package of its
own. The facade re-exports it as `oxipix::density` without a feature and so depends on `oxipix-core` directly. The
codecs stay the caller's choice on their own `image` dependency.
