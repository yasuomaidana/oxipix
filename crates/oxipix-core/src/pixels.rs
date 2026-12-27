//! RGBA pixels to byte planes and back. Internal to the `oxipix` crates: no stability promise.

pub(crate) mod simd;

use crate::rows::for_each_shared_band;
use image::RgbaImage;
use std::mem::MaybeUninit;

/// Red, green, blue and alpha.
pub type Rgba = [u8; 4];

/// Number of pixels of `img`, whose buffer may be longer than the picture.
fn count(img: &RgbaImage) -> usize {
    img.width() as usize * img.height() as usize
}

/// The pixels of `img`.
#[must_use]
pub fn pixels(img: &RgbaImage) -> &[Rgba] {
    &img.as_raw().as_chunks().0[..count(img)]
}

/// The pixels of `img`, to change them.
pub fn pixels_mut(img: &mut RgbaImage) -> &mut [Rgba] {
    let count = count(img);
    &mut img.as_chunks_mut().0[..count]
}

/// The first `N` planes of `pixels`, taken apart in one pass over them.
#[must_use]
pub fn split<const N: usize>(pixels: &[Rgba]) -> [Vec<u8>; N] {
    simd::split(pixels)
}

/// Puts `planes`, which are as long as `pixels`, in the place of the first `N` channels of `pixels`.
///
/// # Panics
///
/// Panics when a plane has another length.
pub fn merge<const N: usize>(pixels: &mut [Rgba], planes: [&[u8]; N]) {
    assert!(planes.iter().all(|plane| plane.len() == pixels.len()));
    for_each_shared_band(MERGE_FROM, pixels, MERGE_ROW, |first, band| {
        let from = first * MERGE_ROW;
        simd::merge_part(band, planes.map(|plane| &plane[from..][..band.len()]));
    });
}

/// Pixels from which [`merge`] is shared among threads.
const MERGE_FROM: usize = crate::rows::PARALLEL_MIN_ELEMENTS;

/// The bands of [`merge`] are multiples of this many pixels, whole blocks, so that only the last band has a tail.
const MERGE_ROW: usize = 16 * BLOCK;

/// Pixels per block of [`deinterleave`] and [`interleave`].
///
/// The length matters: the compiler unrolls a loop over 32 pixels first and then moves single bytes. From 64 it makes
/// vectors of the loops, with one structure load or store (`ld4`, `st4`) per vector on aarch64.
pub(crate) const BLOCK: usize = 64;

/// The four planes of a block of pixels.
#[inline(always)]
pub(crate) fn deinterleave(pixels: &[Rgba; BLOCK]) -> [[u8; BLOCK]; 4] {
    let mut planes = [[0; BLOCK]; 4];
    for i in 0..BLOCK {
        for k in 0..4 {
            planes[k][i] = pixels[i][k];
        }
    }
    planes
}

/// The pixels of a block of four planes.
#[inline(always)]
fn interleave(planes: &[[u8; BLOCK]; 4]) -> [Rgba; BLOCK] {
    let mut pixels = [[0; 4]; BLOCK];
    for i in 0..BLOCK {
        for k in 0..4 {
            pixels[i][k] = planes[k][i];
        }
    }
    pixels
}

/// Writes the first `N` planes of `pixels` to `planes`, which are as long as `pixels`.
#[inline(always)]
fn split_part<const N: usize>(pixels: &[Rgba], planes: &mut [&mut [MaybeUninit<u8>]; N]) {
    let (blocks, rest) = pixels.as_chunks::<BLOCK>();
    let done = blocks.len() * BLOCK;
    for (b, block) in blocks.iter().enumerate() {
        for (to, from) in planes.iter_mut().zip(deinterleave(block)) {
            to[b * BLOCK..][..BLOCK].copy_from_slice(&from.map(MaybeUninit::new));
        }
    }
    for (k, to) in planes.iter_mut().enumerate() {
        for (to, pixel) in to[done..].iter_mut().zip(rest) {
            to.write(pixel[k]);
        }
    }
}

/// [`merge`] on the calling thread.
#[inline(always)]
fn merge_part<const N: usize>(pixels: &mut [Rgba], planes: [&[u8]; N]) {
    let (blocks, rest) = pixels.as_chunks_mut::<BLOCK>();
    let done = blocks.len() * BLOCK;
    for (b, block) in blocks.iter_mut().enumerate() {
        // The channels that no plane replaces keep their bytes.
        let mut all = deinterleave(block);
        for (to, from) in all.iter_mut().zip(planes) {
            to.copy_from_slice(&from[b * BLOCK..][..BLOCK]);
        }
        *block = interleave(&all);
    }
    for (k, from) in planes.iter().enumerate() {
        for (pixel, &value) in rest.iter_mut().zip(&from[done..]) {
            pixel[k] = value;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use rstest::rstest;

    fn colours(count: u32, seed: u32) -> Vec<Rgba> {
        noise(4, count, seed).into_raw().as_chunks().0.to_vec()
    }

    /// Splits and merges `count` pixels and compares every byte with its place in the definition.
    fn check<const N: usize>(count: u32) {
        let mut picture = colours(count, 3);
        let planes: [Vec<u8>; N] = split(&picture);
        for (k, plane) in planes.iter().enumerate() {
            let wanted: Vec<u8> = picture.iter().map(|pixel| pixel[k]).collect();
            assert_eq!(*plane, wanted, "plane {k} of {count}");
        }
        let (before, other) = (picture.clone(), colours(count, 4));
        let planes: [Vec<u8>; N] = split(&other);
        merge(&mut picture, planes.each_ref().map(Vec::as_slice));
        for (i, pixel) in picture.iter().enumerate() {
            let wanted: Rgba =
                std::array::from_fn(|k| [before[i], other[i]][usize::from(k < N)][k]);
            assert_eq!(*pixel, wanted, "pixel {i} of {count}");
        }
    }

    /// Fewer pixels than a vector, odd numbers, whole blocks, blocks with a tail, and several jobs.
    #[rstest]
    #[case(check::<3>)]
    #[case(check::<4>)]
    fn planes_come_apart_and_together(#[case] check: fn(u32)) {
        for count in (0..=130).chain([1023, 1025, 8191, 8193, 40_001]) {
            for min in [0, usize::MAX] {
                with_min_elements(min, || check(count));
            }
        }
    }

    #[test]
    #[should_panic(expected = "plane.len() == pixels.len()")]
    fn a_plane_of_another_length_is_refused() {
        merge(&mut [[0; 4]; 3], [&[1, 2, 3], &[1, 2]]);
    }
}
