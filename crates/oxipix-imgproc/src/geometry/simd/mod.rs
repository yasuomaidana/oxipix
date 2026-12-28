//! Vector bilinear blends for 3- and 4-channel pictures (ADR-0006, rung 2): NEON on aarch64, AVX2 on x86_64
//! processors that have it.
//!
//! The arithmetic is the fixed point of [`super::bilinear`]: the plain-Rust blend there is the reference, and
//! these equal it on every byte.

#[cfg(target_arch = "x86_64")]
mod affine;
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

/// The two rows of neighbours of the pixels of a chunk, eight bytes each: the left and the right neighbour of a
/// pixel, and with three channels two bytes that are not used.
#[cfg(target_arch = "x86_64")]
pub(crate) type Near = [[u64; CHUNK]; 2];

/// The located pixels of a chunk: top-left neighbour (`row` is `u32::MAX` outside the source) and weights.
#[derive(Clone, Copy)]
pub(crate) struct Located<'a> {
    pub(crate) column: &'a [u32; CHUNK],
    pub(crate) row: &'a [u32; CHUNK],
    pub(crate) fx: &'a [u32; CHUNK],
    pub(crate) fy: &'a [u32; CHUNK],
}

/// The positions of an affine row: column `x` reads the source at `((u + du * x) * inverse, (v + dv * x) * inverse)`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
pub(crate) struct Line {
    pub(crate) u: f32,
    pub(crate) v: f32,
    pub(crate) du: f32,
    pub(crate) dv: f32,
    pub(crate) inverse: f32,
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
pub(crate) fn blend<const C: usize>(picture: Picture, located: Located, out: &mut [u8]) {
    neon::blend::<C>(picture, located, out);
}

/// Whether the processor has the AVX2 kernel and it takes a picture of `bytes` bytes: it holds offsets in 32-bit
/// signed lanes. Asked once for a picture, not for every chunk of it.
#[cfg(target_arch = "x86_64")]
pub(crate) fn takes(bytes: usize, (width, height): (usize, usize)) -> bool {
    let fits = (bytes <= i32::MAX as usize) & (width <= 1 << 22) & (height <= 1 << 18);
    fits && std::arch::is_x86_feature_detected!("avx2")
}

/// Blends the first `out.len() / C` located pixels into `out` with the AVX2 kernel; `C` is 3 or 4.
///
/// # Safety
///
/// [`takes`] must hold for the picture.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn blend<const C: usize>(
    picture: Picture,
    located: Located,
    near: (&mut Near, isize),
    out: &mut [std::mem::MaybeUninit<u8>],
) {
    // SAFETY: AVX2 was detected, says the caller.
    unsafe { avx2::blend::<C>(picture, located, near, out) }
}

/// The scratch space of the kernel of affine rows: offsets in pixels and weights of a located chunk, its
/// neighbours, and whether the neighbours go straight into registers instead.
#[cfg(target_arch = "x86_64")]
pub(crate) struct Scratch<'a> {
    pub(crate) offsets: &'a mut [u32; CHUNK],
    pub(crate) fx: &'a mut [u32; CHUNK],
    pub(crate) fy: &'a mut [u32; CHUNK],
    pub(crate) near: &'a mut Near,
    pub(crate) registers: bool,
}

/// Fills the first `n` pixels of `out`, those of a destination row from column `start` on, from the positions of
/// `line`, all inside the picture, with the AVX2 kernel; `C` is 3 or 4 and `last` the largest top-left neighbour.
/// Up to seven pixels after them are written too, with any value, where `out` holds them.
///
/// # Safety
///
/// [`takes`] must hold for the picture.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn along<const C: usize>(
    picture: Picture,
    last: (u32, u32),
    line: (Line, usize, usize),
    scratch: Scratch,
    out: &mut [std::mem::MaybeUninit<u8>],
) {
    // SAFETY: AVX2 was detected, says the caller.
    unsafe { affine::along::<C>(picture, last, line, scratch, out) }
}

/// [`affine::span`].
///
/// # Safety
///
/// The processor must have AVX2.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn span(line: Line, n: usize, limit: (f32, f32)) -> std::ops::Range<usize> {
    // SAFETY: AVX2 was detected, says the caller.
    unsafe { affine::span(line, n, limit) }
}
