# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Performance

- `rows::for_each_fine_band`: the calling thread takes bands too, so calls of a few hundred microseconds do not
  wait for the rayon pool to wake (OXI-170).

### Added

- `rows::on_pool_thread`: whether the calling thread belongs to a rayon pool (OXI-170).
- `rows::for_each_fine_band`: bands of eight rows, for kernels whose rows differ in cost (OXI-165).

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-core` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
