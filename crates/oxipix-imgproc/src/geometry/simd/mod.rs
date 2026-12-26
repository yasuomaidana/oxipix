//! Vector bilinear blends for 3- and 4-channel pictures (ADR-0006, rung 2): NEON on aarch64, AVX2 on x86_64
//! processors that have it.
//!
//! The arithmetic is the fixed point of [`super::bilinear`]: the plain-Rust blend there is the reference, and
//! these equal it on every byte.

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;

use super::bilinear::CHUNK;

/// The source picture: interleaved bytes, `width` pixels per row, `down` bytes to the lower neighbour.
#[derive(Clone, Copy)]
pub(crate) struct Picture<'a> {
    bytes: &'a [u8],
    width: usize,
    down: usize,
    /// Offsets below this have eight whole bytes in both rows of neighbours.
    whole: usize,
}

impl<'a> Picture<'a> {
    pub(crate) fn new(bytes: &'a [u8], width: usize, down: usize) -> Self {
        Self {
            bytes,
            width,
            down,
            whole: bytes.len().saturating_sub(down.saturating_add(7)),
        }
    }
}

/// The located pixels of a chunk: top-left neighbour (`row` is `u32::MAX` outside the source) and weights.
#[derive(Clone, Copy)]
pub(crate) struct Located<'a> {
    pub(crate) column: &'a [u32; CHUNK],
    pub(crate) row: &'a [u32; CHUNK],
    pub(crate) fx: &'a [u32; CHUNK],
    pub(crate) fy: &'a [u32; CHUNK],
}

/// The eight bytes of each row of neighbours, `at` and `picture.down` bytes further on. Bytes past the end of
/// the picture read as zero: they only stand for neighbours of weight zero or for bytes that are not used.
#[inline(always)]
fn rows(picture: Picture, at: usize) -> (u64, u64) {
    let Picture {
        bytes, down, whole, ..
    } = picture;
    if at < whole {
        let eight = |from: usize| {
            // SAFETY: `from <= at + down`, and `at < whole` means `at + down + 8 <= bytes.len()`, see
            // `Picture::new`; a `[u8; 8]` has no alignment to keep.
            u64::from_le_bytes(unsafe { bytes.as_ptr().add(from).cast::<[u8; 8]>().read() })
        };
        (eight(at), eight(at + down))
    } else {
        (at_the_end(bytes, at), at_the_end(bytes, at + down))
    }
}

/// The last bytes of the picture from `at`, filled up with zeros to eight.
#[cold]
#[inline(never)]
fn at_the_end(bytes: &[u8], at: usize) -> u64 {
    let mut eight = [0u8; 8];
    let rest = &bytes[at..bytes.len().min(at + 8)];
    eight[..rest.len()].copy_from_slice(rest);
    u64::from_le_bytes(eight)
}

/// Blends the first `out.len() / C` located pixels into `out` if the processor has a vector kernel, and says
/// whether it had; `C` is 3 or 4.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
#[inline(always)]
pub(crate) fn blend<const C: usize>(picture: Picture, located: Located, out: &mut [u8]) -> bool {
    neon::blend::<C>(picture, located, out);
    true
}

/// The positions of a source picture: the largest inside it, and the largest top-left neighbour.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Bounds {
    pub(crate) limit: (f32, f32),
    pub(crate) last: (u32, u32),
}

/// The lanes [`locate`] writes, those [`Located`] reads.
#[cfg(target_arch = "x86_64")]
pub(crate) struct LocatedMut<'a> {
    pub(crate) column: &'a mut [u32; CHUNK],
    pub(crate) row: &'a mut [u32; CHUNK],
    pub(crate) fx: &'a mut [u32; CHUNK],
    pub(crate) fy: &'a mut [u32; CHUNK],
}

/// Whether the AVX2 kernels, which hold offsets and fixed-point positions in 32-bit signed lanes, take a picture
/// of `bytes` bytes.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fits(bytes: usize, (width, height): (usize, usize)) -> bool {
    (bytes <= i32::MAX as usize) & (width <= 1 << 22) & (height <= 1 << 18)
}

/// Locates up to a chunk of source positions on vectors if the processor and the size of the source (`bytes`
/// long, `bounds`) allow it, and then says whether any of them is inside the source.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn locate(
    bytes: usize,
    bounds: Bounds,
    positions: &[(f32, f32)],
    located: LocatedMut,
) -> Option<bool> {
    let size = (bounds.limit.0 as usize + 1, bounds.limit.1 as usize + 1);
    let found = std::arch::is_x86_feature_detected!("avx2") && fits(bytes, size);
    // SAFETY: AVX2 was detected.
    found.then(|| unsafe { avx2::locate(bounds, positions, located) })
}

/// Blends the first `out.len() / C` located pixels into `out` if the processor has a vector kernel, and says
/// whether it had; `C` is 3 or 4.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn blend<const C: usize>(picture: Picture, located: Located, out: &mut [u8]) -> bool {
    let height = picture.bytes.len() / (picture.width * C);
    let found = std::arch::is_x86_feature_detected!("avx2")
        && fits(picture.bytes.len(), (picture.width, height));
    // SAFETY: AVX2 was detected.
    found.then(|| unsafe { avx2::blend::<C>(picture, located, out) });
    found
}
