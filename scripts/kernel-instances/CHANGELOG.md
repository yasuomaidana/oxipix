# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- The calls to the Gaussian blur (grey and colour) and to the median 3x3 and 5x5, for the check that the kernels are
  compiled inside oxipix-imgproc and keep their speed with `codegen-units = 1` (OXI-224).
