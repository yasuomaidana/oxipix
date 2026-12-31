# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). All oxipix crates share one version.

## [Unreleased]

### Changed

- **Breaking:** `MosaicError` is `#[non_exhaustive]`, so later kinds of errors break no caller. A `match` outside the
  crate needs a `_` arm (OXI-231).
- `stitch_panorama` registers photos of pages of text: ORB keypoints spread over the frame propose the maps, and block
  correlation refines them. Frames turned against each other, unevenly lit or full of repeated letters now stitch. A
  map is taken only when a survey of the shared part finds no print that contradicts it, seen from either frame, and
  when that part is large enough; a single changed digit or very faint print is often missed; an offset that is not
  the only good one is an error instead of a wrong panorama ([#96](https://github.com/yasuomaidana/oxipix/issues/96),
  OXI-193). The API is unchanged; results differ by parts of a pixel, some pairs with less than a fifth in common are
  now refused, and the error texts gain "look the same at more than one offset".
- `stitch_panorama` keeps every pixel that a frame covers: the outermost rows and columns came out white when a frame's
  shorter side was 2048 pixels or more, or when its map was off by a fraction of a pixel (OXI-193).
- `stitch_panorama` accepts photos whose noise is not the same all over: JPEG below about 8 megapixels, partly
  overexposed or whitened paper, a receipt on a dark table. Print is what neighbouring pixels have in common, more than
  in blank paper near by, not what exceeds one measure of the noise. Fewer pairs with other faint print below the same
  header are joined, and photos of 8 and 9 megapixels are compared at 3 megapixels instead of 2 (OXI-220).
- **Breaking with `default-features = false`:** `estimate_orthogonal_drift_ecc` is behind the new feature `fft`, which
  is on by default; add `"fft"` to your features to keep it. Nothing changes with default features (OXI-216).
- Faster page functions with unchanged results (OXI-211): `unwarp_quad_rgba` of an upright quadrilateral copies rows,
  `detect_strip_overlap_zmad` ranks the overlaps with integers and computes the exact score only for the best ones,
  and `stitch_pair_vertical`, `stitch_pair_horizontal` and `stitch_frames_feathered` blend only the pixels that two
  sections or frames share. With `parallel` all of them use several threads on large pictures.

### Added

- `find_strip_overlap`: the overlap and the drift of two strips together with a proof (`StripOverlap`: how alike they are,
  how many lines have print, the best other place, and one number to compare axes and pairs), or the reason why they
  are not joined (`OverlapRefusal`: too small, blank, not alike, or alike at several places)
  ([#146](https://github.com/yasuomaidana/oxipix/issues/146), OXI-230). On scanned A4 pages it takes 1 to 5 times as long
  as `cv::matchTemplate` that looks for the top strip only; a faster search is
  [#149](https://github.com/yasuomaidana/oxipix/issues/149) (OXI-232).
- `try_stitch_panorama`: `stitch_panorama` whose error (`PanoramaError`) names the two frames that were not joined and the
  reason as an `OverlapRefusal`. The errors of `stitch_panorama` are unchanged (OXI-230).
- `map_rgb_planes`: `map_rgb_channels` for a closure that works on `GrayImage`s, without a copy per plane (OXI-210).

### Performance

- `map_rgb_channels` and `map_rgb_planes` on a picture whose alpha is the same in every pixel, and `map_rgba_channels`
  on any picture, put the planes back without reading the picture. A picture whose alpha varies is handled as before,
  and so is every picture on x86_64, where this saved nothing. Every output byte is unchanged (OXI-214).
- `map_rgb_channels` and `map_rgba_channels` take the planes apart in one pass over the picture and put them back in one,
  with AVX2 where the CPU has it and on threads with `parallel`, instead of two passes per channel. The memory peak is
  during the last call of the closure, when all planes and the result being made are held: four planes for
  `map_rgb_channels`, where it was two. Every output byte is unchanged (OXI-210).

### Changed

- `map_rgb_channels` and `map_rgba_channels` leave the picture unchanged when the closure panics. Before, the channels
  that were already finished had been written (OXI-210).

## [0.2.1] - 2026-12-15

### Changed

- No code change; the version moves with the rest of the workspace.

## [0.2.0] - 2026-12-14

### Added

- `oxipix-mosaic` split out of the `oxipix` crate (OXI-116). First release. Earlier history is in the
  [`oxipix` changelog](https://github.com/yasuomaidana/oxipix/blob/main/CHANGELOG.md).
