//! Planes that are filled without being zeroed first, by the threads that take their bands.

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
