# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

## [0.3.1] - 2026-12-31

### Added

- `density`: `read_density`, `encode_with_density` and `set_density`, the physical pixel density of PNG and JPEG files
  (OXI-199).

## [0.3.0] - 2026-12-31

### Performance

- `pixels::merge_with_rest`: writes whole pixels without reading the picture where `pixels::split_with_rest` found
  the channels that stay to be the same in every pixel (the alpha of an opaque picture), and always for four planes.
  On x86_64 the split does not look and three planes are merged as before, because the look cost more than it
  saved there. Every output byte is unchanged (OXI-214).
- `luma::rgba_to_luma_vec`: AVX2 (chosen at run time) and NEON kernels that need no division, on row bands with
  `parallel`, into a buffer that is not zeroed first. Every output byte is unchanged (OXI-210).
- `rows::map_row_bands`: a pool of one thread gets all rows in one band (OXI-212).
- `rows::for_each_fine_band`: the calling thread takes bands too, so calls of a few hundred microseconds do not
  wait for the rayon pool to wake (OXI-170).
- `rows::for_each_fine_band`: a caller outside a rayon pool and its helpers spin for the next band, and the caller
  spins briefly for the last helper instead of sleeping (OXI-176).
- `rows::for_each_fine_band`: a thread of a rayon pool with less than 1 MiB to fill takes bands at once alongside one
  task per other thread, as a caller outside the pool does, and ends the tasks no thread has claimed itself. Larger
  outputs, and a pool of one thread, keep rayon's splitting (OXI-188).


### Added

- `pixels`: internal split and merge of RGBA pixels and byte planes, on row bands with `parallel` (OXI-210).
- `rows::on_pool_thread`: whether the calling thread belongs to a rayon pool (OXI-170).
- `rows::for_each_fine_band`: bands of eight rows, for kernels whose rows differ in cost (OXI-165).
- `rows::for_each_shared_band`: about eight bands per thread with the calling thread taking part, for short kernels
  (OXI-177).
- `rows::on_single_thread_pool`: whether the caller is on a rayon pool of one thread (OXI-188).
- `rows::for_each_taken_band`: shared bands that a thread of the pool takes one at a time itself (OXI-188).

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-core` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
