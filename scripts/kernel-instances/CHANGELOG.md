# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The calls to the Gaussian blur (grey and colour) and to the median 3x3 and 5x5, for the check that the kernels are
  compiled inside oxipix-imgproc and keep their speed with `codegen-units = 1` (OXI-224).
- The calls to `gaussian_blur_into` and `gaussian_blur_radius_into`, with windows of 5, 7 and 11 taps: the forms that
  write into a picture the caller keeps are compiled inside oxipix-imgproc as well (OXI-223).

### Changed

- The check fails in both directions: also when a call is more than 1.5 times slower with the default profile than
  with `codegen-units = 1`, which is what the window of 11 taps was (seven times). And it fails when a vector
  instruction of `core::arch` is left as a function of its own in the calling binary (OXI-223).
