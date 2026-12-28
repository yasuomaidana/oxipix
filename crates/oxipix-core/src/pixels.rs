//! RGBA pixels to byte planes and back. Internal to the `oxipix` crates: no stability promise.

pub(crate) mod simd;

/// Bench only: which hand-out `planes_from` uses; from 10 on the output lines are zeroed with `dc zva` first.
#[doc(hidden)]
pub static DIAG: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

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
    split_with_rest(pixels).0
}

/// [`split`], and a pixel that has the other channels of every pixel, where they are the same in all of them, as the
/// alpha of an opaque picture is. [`merge_with_rest`] then does not have to read the picture.
#[must_use]
pub fn split_with_rest<const N: usize>(pixels: &[Rgba]) -> ([Vec<u8>; N], Option<Rgba>) {
    simd::split(pixels)
}

/// Puts `planes`, which are as long as `pixels`, in the place of the first `N` channels of `pixels`.
///
/// # Panics
///
/// Panics when a plane has another length.
pub fn merge<const N: usize>(pixels: &mut [Rgba], planes: [&[u8]; N]) {
    merge_with_rest(pixels, planes, None);
}

/// [`merge`] for pixels whose other channels are those of `rest` in every pixel, as [`split_with_rest`] found: whole
/// pixels are written and the picture is not read, which saves a third of the memory the merge moves.
///
/// # Panics
///
/// Panics when a plane has another length.
pub fn merge_with_rest<const N: usize>(
    pixels: &mut [Rgba],
    planes: [&[u8]; N],
    rest: Option<Rgba>,
) {
    assert!(planes.iter().all(|plane| plane.len() == pixels.len()));
    // Four planes leave no channel to keep.
    let rest = if N == 4 { Some([0; 4]) } else { rest };
    let zva = DIAG.load(std::sync::atomic::Ordering::Relaxed) >= 10 && rest.is_some();
    for_each_shared_band(MERGE_FROM, pixels, MERGE_ROW, |first, band| {
        let from = first * MERGE_ROW;
        if zva {
            for (n, part) in band.chunks_mut(2048).enumerate() {
                simd::zero_lines(part.as_mut_ptr().cast(), part.len() * 4);
                let at = from + n * 2048;
                simd::merge_part(part, planes.map(|plane| &plane[at..][..part.len()]), rest);
            }
            return;
        }
        simd::merge_part(band, planes.map(|plane| &plane[from..][..band.len()]), rest);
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

/// Writes the first `N` planes of `pixels` to `planes`, which are as long as `pixels`, and returns whether the other
/// channels of every pixel are those of `like`.
#[inline(always)]
fn split_part<const N: usize>(
    pixels: &[Rgba],
    planes: &mut [&mut [MaybeUninit<u8>]; N],
    like: Rgba,
) -> bool {
    let (blocks, rest) = pixels.as_chunks::<BLOCK>();
    let done = blocks.len() * BLOCK;
    // The bits in which a channel that stays behind differs from `like`, gathered without a branch per block.
    let mut differs = [0u8; BLOCK];
    for (b, block) in blocks.iter().enumerate() {
        let all = deinterleave(block);
        for (to, from) in planes.iter_mut().zip(all) {
            to[b * BLOCK..][..BLOCK].copy_from_slice(&from.map(MaybeUninit::new));
        }
        for (plane, &same) in all.iter().zip(&like).skip(N) {
            for (bits, value) in differs.iter_mut().zip(plane) {
                *bits |= value ^ same;
            }
        }
    }
    for (k, to) in planes.iter_mut().enumerate() {
        for (to, pixel) in to[done..].iter_mut().zip(rest) {
            to.write(pixel[k]);
        }
    }
    let tail = rest.iter().all(|pixel| pixel[N..] == like[N..]);
    tail && differs == [0; BLOCK]
}

/// [`merge_with_rest`] on the calling thread.
#[inline(always)]
fn merge_part<const N: usize>(pixels: &mut [Rgba], planes: [&[u8]; N], rest: Option<Rgba>) {
    match rest {
        // The channels that no plane replaces keep their bytes, which are those of `rest`.
        Some(rest) => merge_blocks(pixels, planes, |_| rest.map(|value| [value; BLOCK])),
        None => merge_blocks(pixels, planes, deinterleave),
    }
}

/// Puts `planes` in the place of the first `N` channels of `pixels`; `kept(block)` is what the four channels of a
/// block hold when it is not read.
#[inline(always)]
fn merge_blocks<const N: usize>(
    pixels: &mut [Rgba],
    planes: [&[u8]; N],
    kept: impl Fn(&[Rgba; BLOCK]) -> [[u8; BLOCK]; 4],
) {
    let (blocks, rest) = pixels.as_chunks_mut::<BLOCK>();
    let done = blocks.len() * BLOCK;
    for (b, block) in blocks.iter_mut().enumerate() {
        let mut all = kept(block);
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

    /// Pictures of `count` pixels whose alpha differs everywhere, nowhere, and only in the last pixel, in the first, in
    /// one in the middle and in the last row of 37.
    fn alphas(count: u32) -> Vec<Vec<Rgba>> {
        let varied = colours(count, 3);
        let mut opaque = varied.clone();
        opaque.iter_mut().for_each(|pixel| pixel[3] = 255);
        let count = count as usize;
        let places = [
            count.saturating_sub(1)..count,
            0..count.min(1),
            count / 2..(count / 2 + 1).min(count),
            count.saturating_sub(37)..count,
        ];
        let with = |place: std::ops::Range<usize>| {
            let mut picture = opaque.clone();
            picture[place].iter_mut().for_each(|pixel| pixel[3] = 7);
            picture
        };
        let marked = places.map(with);
        [vec![varied, opaque], marked.to_vec()].concat()
    }

    /// Splits and merges `picture` and compares every byte with its place in the definition.
    fn check<const N: usize>(picture: &[Rgba]) {
        let count = picture.len();
        let (planes, rest) = split_with_rest::<N>(picture);
        for (k, plane) in planes.iter().enumerate() {
            let wanted: Vec<u8> = picture.iter().map(|pixel| pixel[k]).collect();
            assert_eq!(*plane, wanted, "plane {k} of {count}");
        }
        assert_eq!(split::<N>(picture), planes);
        let first = picture.first().copied().unwrap_or_default();
        let same = picture.iter().all(|pixel| pixel[N..] == first[N..]);
        assert_eq!(rest, same.then_some(first), "rest of {count}");
        let other = colours(count as u32, 4);
        let planes: [Vec<u8>; N] = split(&other);
        // With what the split found, and without it.
        for rest in [rest, None] {
            let mut merged = picture.to_vec();
            merge_with_rest(&mut merged, planes.each_ref().map(Vec::as_slice), rest);
            for (i, pixel) in merged.iter().enumerate() {
                let wanted: Rgba =
                    std::array::from_fn(|k| [picture[i], other[i]][usize::from(k < N)][k]);
                assert_eq!(*pixel, wanted, "pixel {i} of {count}");
            }
        }
    }

    /// Fewer pixels than a vector, odd numbers, whole blocks, blocks with a tail, and several jobs; with every kind
    /// of alpha, because an alpha that is the same everywhere is written without reading the picture.
    #[rstest]
    #[case(check::<3>)]
    #[case(check::<4>)]
    fn planes_come_apart_and_together(#[case] check: fn(&[Rgba])) {
        for count in (0..=130).chain([1023, 1025, 8191, 8193, 40_001]) {
            for picture in alphas(count) {
                for min in [0, usize::MAX] {
                    with_min_elements(min, || check(&picture));
                }
            }
        }
    }

    /// `merge` reads the picture, whatever its alpha.
    #[test]
    fn a_plain_merge_keeps_the_other_channels() {
        let mut picture = colours(300, 3);
        let before = picture.clone();
        let planes: [Vec<u8>; 3] = split(&colours(300, 4));
        merge(&mut picture, planes.each_ref().map(Vec::as_slice));
        assert!(
            picture
                .iter()
                .zip(&before)
                .all(|(now, was)| now[3] == was[3])
        );
        assert!(
            picture
                .iter()
                .zip(&before)
                .any(|(now, was)| now[..3] != was[..3])
        );
    }

    #[test]
    #[should_panic(expected = "plane.len() == pixels.len()")]
    fn a_plane_of_another_length_is_refused() {
        merge(&mut [[0; 4]; 3], [&[1, 2, 3], &[1, 2]]);
    }
}
