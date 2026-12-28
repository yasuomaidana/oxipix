//! Planes that are filled without being zeroed first, by the threads that take their bands, and the loops of
//! [`super`] compiled for AVX2, chosen at run time.

#![deny(unsafe_op_in_unsafe_fn)]

use super::Rgba;
use crate::rows::{PARALLEL_MIN_ELEMENTS, for_each_shared_band};
use std::mem::MaybeUninit;

/// Pixels in a job: a multiple of every vector length, so that only the last job has a tail.
const JOB: usize = 1 << 13;

/// `N` planes with one byte per pixel, filled by `convert(pixels, planes)` on parts of the picture.
///
/// # Safety
///
/// `convert` must write every byte of the planes it gets, which are as long as its pixels.
pub(crate) unsafe fn planes_from<const N: usize>(
    pixels: &[Rgba],
    convert: impl Fn(&[Rgba], &mut [&mut [MaybeUninit<u8>]; N]) + Sync,
) -> [Vec<u8>; N] {
    let mut planes = [(); N].map(|()| Vec::with_capacity(pixels.len()));
    let mut parts = planes
        .each_mut()
        .map(|plane| plane.spare_capacity_mut()[..pixels.len()].chunks_mut(JOB));
    let mut jobs: Vec<_> = pixels
        .chunks(JOB)
        .map(|from| {
            let to = parts.each_mut().map(|part| part.next().expect("a part"));
            (from, to)
        })
        .collect();
    let least = PARALLEL_MIN_ELEMENTS / JOB;
    for_each_shared_band(least, &mut jobs, 1, |_, jobs| {
        for (from, to) in jobs {
            convert(from, to);
        }
    });
    for plane in &mut planes {
        // SAFETY: the jobs cover the first `pixels.len()` bytes of the capacity, and the caller guarantees that
        // `convert` wrote every byte of each.
        unsafe { plane.set_len(pixels.len()) };
    }
    planes
}

/// [`super::split`].
pub(super) fn split<const N: usize>(pixels: &[Rgba]) -> [Vec<u8>; N] {
    // SAFETY: `split_part` writes a byte of every plane for each pixel it gets, with and without AVX2.
    unsafe { planes_from(pixels, split_part) }
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) use super::merge_part;
#[cfg(not(target_arch = "x86_64"))]
use super::split_part;
#[cfg(target_arch = "x86_64")]
pub(super) use x86::merge_part;
#[cfg(target_arch = "x86_64")]
use x86::split_part;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::Rgba;
    use std::mem::MaybeUninit;

    /// The function `$name` of [`super::super`], compiled for AVX2 where the CPU has it.
    macro_rules! with_avx2 {
        ($name:ident, $($arg:ident: $type:ty),*) => {
            pub(in super::super) fn $name<const N: usize>($($arg: $type),*) {
                #[target_feature(enable = "avx2")]
                fn vector<const N: usize>($($arg: $type),*) {
                    super::super::$name($($arg),*);
                }
                // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2.
                let vector: fn($($type),*) = |$($arg),*| unsafe { vector($($arg),*) };
                let avx2 = is_x86_feature_detected!("avx2");
                let run = if avx2 { vector } else { super::super::$name };
                run($($arg),*);
            }
        };
    }

    with_avx2!(split_part, pixels: &[Rgba], planes: &mut [&mut [MaybeUninit<u8>]; N]);
    with_avx2!(merge_part, pixels: &mut [Rgba], planes: [&[u8]; N]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;

    /// The loops for the baseline CPU, which a CPU with AVX2 does not run by itself.
    #[test]
    fn the_plain_loops_equal_the_chosen_ones() {
        for count in (0..=130).chain([1023, 8193]) {
            let bytes = noise(4, count, 5).into_raw();
            let pixels = bytes.as_chunks::<4>().0;
            // SAFETY: `split_part` writes a byte of every plane for each pixel it gets.
            let plain: [Vec<u8>; 3] = unsafe { planes_from(pixels, super::super::split_part) };
            assert_eq!(plain, split(pixels), "{count}");
            let [mut one, mut other] = [pixels.to_vec(), pixels.to_vec()];
            // Red goes to green and so on, so that a merge that does nothing is seen.
            let planes = [&plain[1][..], &plain[2], &plain[0]];
            super::super::merge_part(&mut one, planes);
            merge_part(&mut other, planes);
            assert_eq!(one, other, "{count}");
        }
    }
}
