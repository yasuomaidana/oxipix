//! NEON bilinear blend for 3- and 4-channel pictures, four pixels at a time (ADR-0006, rung 2).
//!
//! The arithmetic is the fixed point of [`super::bilinear`]: the plain-Rust blend there is the reference, and
//! this one equals it on every byte. What differs is the memory access: the two neighbours of a row are one
//! 8-byte load instead of `2 * C` byte loads and stores into planes, and the right neighbour is that load
//! shifted by `C` bytes. A group of four pixels that reads wholly inside the picture loads straight into
//! vector registers; any other group, and the end of a chunk, goes two pixels at a time.

use super::bilinear::CHUNK;
use std::arch::aarch64::{
    uint8x8_t, uint8x16_t, uint16x4_t, uint16x8_t, vcombine_u8, vcombine_u16, vcreate_u8,
    vdup_lane_u16, vdup_n_u16, vdupq_n_s64, vget_high_u16, vget_lane_u64, vget_low_u8,
    vget_low_u16, vld1_u8, vld1q_u8, vld1q_u32, vmlal_lane_u16, vmlal_u16, vmlaq_u16, vmlsl_u16,
    vmovn_u32, vmovn_u64, vmull_lane_u16, vqtbl1q_u8, vreinterpret_u64_u8, vreinterpretq_u8_u32,
    vreinterpretq_u16_u32, vreinterpretq_u32_u8, vreinterpretq_u32_u64, vreinterpretq_u64_u8,
    vrshrn_high_n_u16, vrshrn_n_u16, vshll_high_n_u8, vshll_n_u8, vshll_n_u16, vshlq_u64,
    vshrn_n_u32, vst1q_u8, vsub_u16, vsubl_high_u8, vsubl_u8, vuzp1q_u32, vuzp2q_u16,
};

/// The source picture: interleaved bytes, `width` pixels per row, `down` bytes to the lower neighbour.
#[derive(Clone, Copy)]
pub(super) struct Picture<'a> {
    bytes: &'a [u8],
    width: usize,
    down: usize,
    /// Offsets below this have eight whole bytes in both rows of neighbours.
    whole: usize,
}

impl<'a> Picture<'a> {
    pub(super) fn new(bytes: &'a [u8], width: usize, down: usize) -> Self {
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
pub(super) struct Located<'a> {
    pub(super) column: &'a [u32; CHUNK],
    pub(super) row: &'a [u32; CHUNK],
    pub(super) fx: &'a [u32; CHUNK],
    pub(super) fy: &'a [u32; CHUNK],
}

/// What one destination pixel reads: the eight bytes at its top-left neighbour and at the one below, both
/// zero outside the source, and its weights of the right and lower neighbours.
#[derive(Clone, Copy, Default)]
struct Tap {
    top: u64,
    bottom: u64,
    fx: u16,
    fy: u16,
}

#[inline(always)]
fn tap<const C: usize>(picture: Picture, located: Located, i: usize) -> Tap {
    let row = located.row[i];
    if row == u32::MAX {
        return Tap::default();
    }
    let at = (row as usize * picture.width + located.column[i] as usize) * C;
    let (top, bottom) = rows(picture, at);
    Tap {
        top,
        bottom,
        fx: located.fx[i] as u16,
        fy: located.fy[i] as u16,
    }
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

/// The four bytes from the start of each half: the left neighbours of two pixels, or after a shift by `C`
/// bytes the right ones.
#[inline]
#[target_feature(enable = "neon")]
fn words(both: uint8x16_t) -> uint8x8_t {
    let low = vmovn_u64(vreinterpretq_u64_u8(both));
    std::arch::aarch64::vreinterpret_u8_u32(low)
}

/// The blend across of one row of two pixels: `256 * left + (right - left) * fx` in four lanes each.
#[inline]
#[target_feature(enable = "neon")]
fn across<const C: usize>(first: u64, second: u64, fx: uint16x8_t) -> uint16x8_t {
    lerp::<C>(vcombine_u8(vcreate_u8(first), vcreate_u8(second)), fx)
}

/// [`across`] of the two rows already in the halves of a vector.
#[inline]
#[target_feature(enable = "neon")]
fn lerp<const C: usize>(both: uint8x16_t, fx: uint16x8_t) -> uint16x8_t {
    let halves = vreinterpretq_u64_u8(both);
    // A shift by a constant in every instantiation, written without a branch on `C`.
    let shifted = vshlq_u64(halves, vdupq_n_s64(-8 * C as i64));
    let left = words(both);
    let right = std::arch::aarch64::vreinterpret_u8_u32(vmovn_u64(shifted));
    vmlaq_u16(vshll_n_u8::<8>(left), vsubl_u8(right, left), fx)
}

/// `(top * (4096 - fy) + bottom * fy) >> 16` in four lanes.
#[inline]
#[target_feature(enable = "neon")]
fn between(top: uint16x4_t, bottom: uint16x4_t, fy: uint16x4_t) -> uint16x4_t {
    let sum = vmlal_u16(vshll_n_u16::<12>(top), bottom, fy);
    vshrn_n_u32::<16>(vmlsl_u16(sum, top, fy))
}

/// The four channel bytes of two pixels.
#[inline]
#[target_feature(enable = "neon")]
fn pair<const C: usize>(first: Tap, second: Tap) -> u64 {
    let fx = vcombine_u16(vdup_n_u16(first.fx), vdup_n_u16(second.fx));
    let top = across::<C>(first.top, second.top, fx);
    let bottom = across::<C>(first.bottom, second.bottom, fx);
    let low = between(
        vget_low_u16(top),
        vget_low_u16(bottom),
        vdup_n_u16(first.fy),
    );
    let high = between(
        vget_high_u16(top),
        vget_high_u16(bottom),
        vdup_n_u16(second.fy),
    );
    let narrowed = vrshrn_n_u16::<4>(vcombine_u16(low, high));
    vget_lane_u64::<0>(vreinterpret_u64_u8(narrowed))
}

/// The four channel bytes of four pixels whose neighbours start at `at`, every one below `picture.whole`.
///
/// # Safety
///
/// Every element of `at` must be below `picture.whole`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn quad<const C: usize>(
    picture: Picture,
    at: [usize; 4],
    fx: &[u32; 4],
    fy: &[u32; 4],
) -> uint8x16_t {
    let start = picture.bytes.as_ptr();
    let two = |first: usize, second: usize| {
        // SAFETY: `first` and `second` are at most `down` bytes past an element of `at`, which is below
        // `whole`, so eight bytes from each are inside the picture, see `Picture::new`.
        unsafe { vcombine_u8(vld1_u8(start.add(first)), vld1_u8(start.add(second))) }
    };
    let down = picture.down;
    let (top01, top23) = (two(at[0], at[1]), two(at[2], at[3]));
    let (bottom01, bottom23) = (
        two(at[0] + down, at[1] + down),
        two(at[2] + down, at[3] + down),
    );
    // SAFETY: four `u32` behind each reference.
    let (fx, fy) = unsafe {
        (
            vmovn_u32(vld1q_u32(fx.as_ptr())),
            vmovn_u32(vld1q_u32(fy.as_ptr())),
        )
    };
    let fx01 = vcombine_u16(vdup_lane_u16::<0>(fx), vdup_lane_u16::<1>(fx));
    let fx23 = vcombine_u16(vdup_lane_u16::<2>(fx), vdup_lane_u16::<3>(fx));
    let (top01, top23) = lerp_four::<C>(top01, top23, [fx01, fx23]);
    let (bottom01, bottom23) = lerp_four::<C>(bottom01, bottom23, [fx01, fx23]);
    let gy = vsub_u16(vdup_n_u16(4096), fy);
    // `top * (4096 - fy) + bottom * fy` of each pixel, four channels in 32-bit lanes.
    macro_rules! sum {
        ($half:ident, $top:ident, $bottom:ident, $pixel:literal) => {
            vreinterpretq_u16_u32(vmlal_lane_u16::<$pixel>(
                vmull_lane_u16::<$pixel>($half($top), gy),
                $half($bottom),
                fy,
            ))
        };
    }
    // The odd 16-bit lanes of two sums are their values shifted right by 16.
    let first = vuzp2q_u16(
        sum!(vget_low_u16, top01, bottom01, 0),
        sum!(vget_high_u16, top01, bottom01, 1),
    );
    let second = vuzp2q_u16(
        sum!(vget_low_u16, top23, bottom23, 2),
        sum!(vget_high_u16, top23, bottom23, 3),
    );
    vrshrn_high_n_u16::<4>(vrshrn_n_u16::<4>(first), second)
}

/// [`lerp`] of one row of four pixels, two in the halves of each vector: the left neighbours of all four are
/// gathered into one vector and the right ones into another.
#[inline]
#[target_feature(enable = "neon")]
fn lerp_four<const C: usize>(
    first: uint8x16_t,
    second: uint8x16_t,
    [fx01, fx23]: [uint16x8_t; 2],
) -> (uint16x8_t, uint16x8_t) {
    let shift = vdupq_n_s64(-8 * C as i64);
    let right_of =
        |both: uint8x16_t| vreinterpretq_u32_u64(vshlq_u64(vreinterpretq_u64_u8(both), shift));
    let left = vreinterpretq_u8_u32(vuzp1q_u32(
        vreinterpretq_u32_u8(first),
        vreinterpretq_u32_u8(second),
    ));
    let right = vreinterpretq_u8_u32(vuzp1q_u32(right_of(first), right_of(second)));
    (
        vmlaq_u16(
            vshll_n_u8::<8>(vget_low_u8(left)),
            vsubl_u8(vget_low_u8(right), vget_low_u8(left)),
            fx01,
        ),
        vmlaq_u16(vshll_high_n_u8::<8>(left), vsubl_high_u8(right, left), fx23),
    )
}

/// The bytes of four `C`-channel pixels, side by side from lane 0, taken from pixels of four channels each. The
/// lanes left over are written past the pixels, where the next ones go.
#[inline]
#[target_feature(enable = "neon")]
fn packed<const C: usize>(pixels: uint8x16_t) -> uint8x16_t {
    // Lane `k` comes from `k` plus the channels skipped before it; the identity for four channels.
    let lanes: [u8; 16] = std::array::from_fn(|k| (k + k / C * (4 - C)) as u8);
    // SAFETY: sixteen bytes to read.
    vqtbl1q_u8(pixels, unsafe { vld1q_u8(lanes.as_ptr()) })
}

/// Writes the pixels of `bytes`, four channels each, as `C`-channel pixels from the start of `out`: eight bytes
/// at once where there is room (the next pixels overwrite the excess), otherwise as many as `out` holds.
#[inline(always)]
fn store<const C: usize>(out: &mut [u8], bytes: u64) {
    // The first `C` bytes of each half, side by side; all eight bytes for four channels.
    let kept = u64::MAX >> (64 - 8 * C);
    let packed = (bytes & kept) | (((bytes >> 32) & kept) << (8 * C));
    match out.first_chunk_mut::<8>() {
        Some(slot) => *slot = packed.to_le_bytes(),
        None => store_the_end(out, packed, 2 * C),
    }
}

/// [`store`] for the last pixels of `out`: at most `len` bytes of `packed`.
#[cold]
#[inline(never)]
fn store_the_end(out: &mut [u8], packed: u64, len: usize) {
    let n = out.len().min(len);
    out[..n].copy_from_slice(&packed.to_le_bytes()[..n]);
}

/// Blends the first `out.len() / C` located pixels into `out`; `C` is 3 or 4.
#[inline(always)]
pub(super) fn blend<const C: usize>(picture: Picture, located: Located, out: &mut [u8]) {
    // SAFETY: this module is compiled only for targets built with NEON.
    unsafe { blend_lanes::<C>(picture, located, out) }
}

/// [`blend`] with the lanes of NEON.
#[inline]
#[target_feature(enable = "neon")]
fn blend_lanes<const C: usize>(picture: Picture, located: Located, out: &mut [u8]) {
    let n = (out.len() / C).min(CHUNK);
    let mut i = 0;
    while i + 4 <= n {
        // Sixteen bytes are written at once: with three channels the last four are the next pixels'.
        let Some(slot) = out[i * C..].first_chunk_mut::<16>() else {
            break;
        };
        // Rows of pixels inside the source are below the height, so their offsets cannot wrap; an outside pixel
        // (row `u32::MAX`) is told apart by its row, whatever its offset came to.
        let rows: [u32; 4] = std::array::from_fn(|k| located.row[i + k]);
        let at: [usize; 4] = std::array::from_fn(|k| {
            (rows[k] as usize)
                .wrapping_mul(picture.width)
                .wrapping_add(located.column[i + k] as usize)
                .wrapping_mul(C)
        });
        let inside = rows.into_iter().max() != Some(u32::MAX);
        if inside && at[0].max(at[1]).max(at[2].max(at[3])) < picture.whole {
            let fx: [u32; 4] = std::array::from_fn(|k| located.fx[i + k]);
            let fy: [u32; 4] = std::array::from_fn(|k| located.fy[i + k]);
            // SAFETY: every row is inside the source, all of `at` is below `whole`, and `slot` holds sixteen
            // bytes.
            unsafe {
                vst1q_u8(
                    slot.as_mut_ptr(),
                    packed::<C>(quad::<C>(picture, at, &fx, &fy)),
                );
            }
        } else if rows.into_iter().min() == Some(u32::MAX) {
            // Four pixels outside the source: black, and nothing to read.
            *slot = [0; 16];
        } else {
            for k in [i, i + 2] {
                let first = tap::<C>(picture, located, k);
                let second = tap::<C>(picture, located, k + 1);
                store::<C>(&mut out[k * C..], pair::<C>(first, second));
            }
        }
        i += 4;
    }
    while i + 2 <= n {
        let first = tap::<C>(picture, located, i);
        let second = tap::<C>(picture, located, i + 1);
        store::<C>(&mut out[i * C..], pair::<C>(first, second));
        i += 2;
    }
    if i < n {
        let last = tap::<C>(picture, located, i);
        store::<C>(&mut out[i * C..], pair::<C>(last, Tap::default()));
    }
}
