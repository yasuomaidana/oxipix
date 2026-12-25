# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Performance

- `rows::for_each_fine_band`: the calling thread takes bands too, so calls of a few hundred microseconds do not
  wait for the rayon pool to wake (OXI-170).
- `rows::for_each_fine_band`: a caller outside a rayon pool and its helpers spin for the next band, and the caller
  spins briefly for the last helper instead of sleeping (OXI-176).

- `rows::for_each_fine_band` and `rows::for_each_shared_band` called from a thread of a rayon pool share the bands the
  way they do from outside one (the caller takes bands at once, one task per other thread) instead of splitting them
  as a parallel iterator does (OXI-188).

### Added

- `rows::on_pool_thread`: whether the calling thread belongs to a rayon pool (OXI-170).
- `rows::for_each_fine_band`: bands of eight rows, for kernels whose rows differ in cost (OXI-165).
- `rows::for_each_shared_band`: about eight bands per thread with the calling thread taking part, for short kernels
  (OXI-177).
- `rows::on_single_thread_pool`: whether the caller is on a rayon pool of one thread (OXI-188).

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-core` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
