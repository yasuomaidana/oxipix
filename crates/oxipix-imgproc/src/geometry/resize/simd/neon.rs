//! NEON versions of the row kernels of the resize.

use crate::geometry::resize::average_scalar;
use crate::geometry::resize::generic;
use crate::geometry::resize::kleidi::upscale_column;
use core::arch::aarch64::*;
use std::mem::MaybeUninit;

pub(crate) use super::neon_gather::{
    blend_rows, gather_and_blend, gather_pair_and_blend, gather_row,
};

/// NEON [`super::average_rows`].
pub(crate) fn average_rows(
    top: &[u8],
    bottom: &[u8],
    channels: usize,
    out: &mut [MaybeUninit<u8>],
) {
    match channels {
        1 => average_gray(top, bottom, out),
        2 => average_planes::<Two2>(top, bottom, out),
        3 => average_planes::<Three3>(top, bottom, out),
        _ => average_four(top, bottom, out),
    }
}

/// Thirty-two output pixels per step from 64 source pixels of each row, `half` making eight of them from 16.
///
/// Four loads per row in one instruction and four independent chains keep the memory system busier than
/// half the step did (a quarter faster on four channels, which are bound by it).
#[inline(always)]
fn average_blocks(
    (top, bottom): (&[u8], &[u8]),
    channels: usize,
    out: &mut [MaybeUninit<u8>],
    half: impl Fn(uint8x16_t, uint8x16_t) -> uint8x8_t,
) {
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 64, 32>((top, bottom), out) {
        // SAFETY: `t` and `b` are 64 bytes and `o` 32: the extents of the loads and the store.
        unsafe {
            let (t, b) = (vld1q_u8_x4(t.as_ptr()), vld1q_u8_x4(b.as_ptr()));
            let (a, c) = (
                vcombine_u8(half(t.0, b.0), half(t.1, b.1)),
                vcombine_u8(half(t.2, b.2), half(t.3, b.3)),
            );
            vst1q_u8_x2(o.as_mut_ptr().cast::<u8>(), uint8x16x2_t(a, c));
        }
        done += 32;
    }
    if done < out.len() {
        average_scalar(
            &top[2 * done..],
            &bottom[2 * done..],
            channels,
            &mut out[done..],
        );
    }
}

/// Single-channel rows: neighbouring bytes are the pixels to add.
fn average_gray(top: &[u8], bottom: &[u8], out: &mut [MaybeUninit<u8>]) {
    // SAFETY: register arithmetic only.
    average_blocks((top, bottom), 1, out, |a, b| unsafe { average8(a, b) });
}

/// Interleaved channels that are loaded and stored as separate planes.
trait Planes {
    /// Channels per pixel.
    const CHANNELS: usize;
    /// Averages 16 source pixels of each row into 8 output pixels.
    ///
    /// # Safety
    ///
    /// `t` and `b` must be readable for `16 * CHANNELS` bytes and `o` writable for `8 * CHANNELS`.
    unsafe fn average(t: *const u8, b: *const u8, o: *mut u8);
}

/// Two channels.
struct Two2;
/// Three channels.
struct Three3;
impl Planes for Two2 {
    const CHANNELS: usize = 2;
    #[inline(always)]
    unsafe fn average(t: *const u8, b: *const u8, o: *mut u8) {
        // SAFETY: the caller guarantees the extents.
        unsafe {
            let (t, b) = (vld2q_u8(t), vld2q_u8(b));
            vst2_u8(o, uint8x8x2_t(average8(t.0, b.0), average8(t.1, b.1)));
        }
    }
}

impl Planes for Three3 {
    const CHANNELS: usize = 3;
    #[inline(always)]
    unsafe fn average(t: *const u8, b: *const u8, o: *mut u8) {
        // SAFETY: the caller guarantees the extents.
        unsafe {
            let (t, b) = (vld3q_u8(t), vld3q_u8(b));
            let r = uint8x8x3_t(average8(t.0, b.0), average8(t.1, b.1), average8(t.2, b.2));
            vst3_u8(o, r);
        }
    }
}

/// Eight output pixels per step, from 16 source pixels read as planes.
fn average_planes<P: Planes>(top: &[u8], bottom: &[u8], out: &mut [MaybeUninit<u8>]) {
    let (src, dst) = (16 * P::CHANNELS, 8 * P::CHANNELS);
    let mut done = 0;
    for (o, (t, b)) in out
        .chunks_exact_mut(dst)
        .zip(top.chunks_exact(src).zip(bottom.chunks_exact(src)))
    {
        // SAFETY: `t` and `b` hold `16 * CHANNELS` bytes and `o` `8 * CHANNELS`.
        unsafe { P::average(t.as_ptr(), b.as_ptr(), o.as_mut_ptr().cast::<u8>()) };
        done += dst;
    }
    if done < out.len() {
        average_scalar(
            &top[2 * done..],
            &bottom[2 * done..],
            P::CHANNELS,
            &mut out[done..],
        );
    }
}

/// Four-channel pixels, eight output pixels per two steps of 16 bytes: the channels stay interleaved (loading
/// them as planes costs more than the arithmetic), and the sums of the rows are split into the two pixels of
/// each pair as 64-bit halves.
fn average_four(top: &[u8], bottom: &[u8], out: &mut [MaybeUninit<u8>]) {
    // SAFETY: register arithmetic only.
    average_blocks((top, bottom), 4, out, |a, b| unsafe { average_pairs(a, b) });
}

/// The two output pixels from four pixels (16 bytes) of each of two rows.
#[inline(always)]
unsafe fn average_pairs(t: uint8x16_t, b: uint8x16_t) -> uint8x8_t {
    // SAFETY: register arithmetic only.
    unsafe {
        let low = vreinterpretq_u64_u16(vaddl_u8(vget_low_u8(t), vget_low_u8(b)));
        let high = vreinterpretq_u64_u16(vaddl_high_u8(t, b));
        let sum = vaddq_u16(
            vreinterpretq_u16_u64(vuzp1q_u64(low, high)),
            vreinterpretq_u16_u64(vuzp2q_u64(low, high)),
        );
        vrshrn_n_u16::<2>(sum)
    }
}

/// `(a[2i] + a[2i + 1] + b[2i] + b[2i + 1] + 2) >> 2` for 8 values `i`.
#[inline(always)]
unsafe fn average8(a: uint8x16_t, b: uint8x16_t) -> uint8x8_t {
    // SAFETY: register arithmetic only.
    unsafe { vrshrn_n_u16::<2>(vpadalq_u8(vpaddlq_u8(a), b)) }
}

/// NEON [`super::upscale_row`]: an enlargement by two of a row of at least 16 sources blends the rows and
/// the columns in registers. Sixteen outputs come from eight sources and the first of the next eight; the last
/// eight sources are done by one more step whose neighbour past the end repeats the last source (the clamp),
/// and the first output, which is clamped too, is computed alone.
pub(crate) fn upscale_row(
    top: &[u8],
    bottom: &[u8],
    weights: (u16, u16),
    factor: usize,
    scratch: &mut [u16],
    out: super::Out<'_>,
) {
    let width = top.len();
    if factor != 2 || width < 16 {
        return super::upscale_row_two_pass(top, bottom, weights, factor, scratch, out);
    }
    let (w0, w1) = weights;
    // The eight vertical blends at source column `at`.
    let vertical = |at: usize| {
        let (t, b) = (&top[at..at + 8], &bottom[at..at + 8]);
        // SAFETY: `t` and `b` are 8 bytes, the extent of the loads.
        unsafe {
            let (t, b) = (vld1_u8(t.as_ptr()), vld1_u8(b.as_ptr()));
            vmlal_u8(vmull_u8(t, vdup_n_u8(w0 as u8)), b, vdup_n_u8(w1 as u8))
        }
    };
    // Output pair `j` (bytes `2j` and `2j + 1`) is `(p + 3 * c + 8) >> 4` and `(3 * c + n + 8) >> 4` of the
    // vertical blends `p`, `c`, `n` of the sources `j - 1`, `j`, `j + 1`, that is `2 * c` plus the sum of `c`
    // with its neighbour on either side. `ahead` holds these sums with the next source for the eight sources
    // of a step, `behind` those of the eight before (only its last lane is used, for the first source's
    // neighbour on the left). Each pair is one 16-bit lane, the even byte low and the odd one inserted above
    // it, and the 16-byte store at `o` is aligned whenever the row is.
    // SAFETY: register arithmetic and the 16-byte store to `o`, whose extent the callers give.
    let columns = |ahead: uint16x8_t, behind: uint16x8_t, near: uint16x8_t, o: *mut u8| unsafe {
        let left = vextq_u16::<7>(behind, ahead);
        let two_near = vaddq_u16(near, near);
        let even = vrshrq_n_u16::<4>(vaddq_u16(left, two_near));
        let odd = vrshrq_n_u16::<4>(vaddq_u16(ahead, two_near));
        vst1q_u8(o, vreinterpretq_u8_u16(vsliq_n_u16::<8>(even, odd)));
    };
    // The sums with the next source of the eight sources `near`, given the eight after them.
    let sums = |near: uint16x8_t, after: uint16x8_t| unsafe {
        vaddq_u16(near, vextq_u16::<1>(near, after))
    };
    // The vertical blend of source `j`, alone.
    let blend = |j: usize| u16::from(top[j]) * w0 + u16::from(bottom[j]) * w1;
    // A `behind` whose last lane is the sum of the sources `j - 1` and `j`.
    let before = |j: usize| unsafe { vdupq_n_u16(blend(j - 1) + blend(j)) };
    let mut near = vertical(0);
    // The source before the first is the first itself.
    let mut behind = unsafe { vdupq_n_u16(2 * blend(0)) };
    for (k, o) in out
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .take(width / 8 - 1)
        .enumerate()
    {
        let after = vertical(8 * k + 8);
        let ahead = sums(near, after);
        // SAFETY: `o` holds the 16 bytes stored.
        columns(ahead, behind, near, o.as_mut_ptr().cast::<u8>());
        (near, behind) = (after, ahead);
    }
    // The last eight sources: the neighbour of the last one is itself.
    let start = width - 8;
    if !width.is_multiple_of(8) {
        // The whole steps stop short of the last eight sources: the eight before them (overlapping the
        // whole steps) close the gap.
        let (middle, end) = (vertical(start - 8), vertical(start));
        let o = &mut out[2 * start - 16..][..16];
        // SAFETY: `o` holds the 16 bytes stored.
        columns(
            sums(middle, end),
            before(start - 8),
            middle,
            o.as_mut_ptr().cast::<u8>(),
        );
        (near, behind) = (end, before(start));
    }
    // SAFETY: register arithmetic; `o` holds the 16 bytes stored.
    unsafe {
        let repeat = vdupq_laneq_u16::<7>(near);
        let o = &mut out[2 * start..][..16];
        columns(
            sums(near, repeat),
            behind,
            near,
            o.as_mut_ptr().cast::<u8>(),
        );
    }
}

/// NEON [`super::upscale_columns`].
pub(crate) fn upscale_columns(v: &[u16], factor: usize, out: &mut [MaybeUninit<u8>]) {
    // Output `factor * k + factor / 2 + j` blends `v[k]` and `v[k + 1]` with weights `(unit - a, a)`,
    // `a = 2j + 1`. Eight sources `k..k + 8` need `v[k + 8]`.
    let run = v.len().saturating_sub(1) / 8 * 8;
    let start = factor / 2;
    let body = &mut out[start..start + factor * run];
    for (k, chunk) in body.chunks_exact_mut(8 * factor).enumerate() {
        let (near, far) = (&v[8 * k..8 * k + 8], &v[8 * k + 1..8 * k + 9]);
        // SAFETY: `near` and `far` are 8 elements each; `chunk` holds the `8 * factor` bytes stored.
        unsafe {
            let (near, far) = (vld1q_u16(near.as_ptr()), vld1q_u16(far.as_ptr()));
            let o = chunk.as_mut_ptr().cast::<u8>();
            if factor == 2 {
                // `3 * near + far` is `near + far + 2 * near`, and the rounding shift adds the 8.
                let sum = vaddq_u16(near, far);
                let even = vrshrn_n_u16::<4>(vmlaq_n_u16(sum, near, 2));
                let odd = vrshrn_n_u16::<4>(vmlaq_n_u16(sum, far, 2));
                // Interleaving with a zip and one plain store is cheaper than a two-plane store.
                let pairs = vzip_u8(even, odd);
                vst1q_u8(o, vcombine_u8(pairs.0, pairs.1));
            } else {
                let planes = uint8x8x4_t(
                    column::<7, 1, 6>(near, far),
                    column::<5, 3, 6>(near, far),
                    column::<3, 5, 6>(near, far),
                    column::<1, 7, 6>(near, far),
                );
                vst4_u8(o, planes);
            }
        }
    }
    for i in (0..start).chain(start + factor * run..out.len()) {
        out[i].write(upscale_column(v, factor, i));
    }
}

/// `(NEAR * near + FAR * far + unit² / 2) >> SHIFT` with `unit = NEAR + FAR` and `unit² = 1 << SHIFT`.
#[inline(always)]
unsafe fn column<const NEAR: u16, const FAR: u16, const SHIFT: i32>(
    near: uint16x8_t,
    far: uint16x8_t,
) -> uint8x8_t {
    // SAFETY: register arithmetic only.
    unsafe {
        let sum = vmlaq_n_u16(vmulq_n_u16(near, NEAR), far, FAR);
        vshrn_n_u16::<SHIFT>(vaddq_u16(sum, vdupq_n_u16(1 << (SHIFT - 1))))
    }
}

/// [`super::blend_generic`]: the scalar loop is already vector code on NEON.
pub(crate) fn blend_generic(top: &[i16], bottom: &[i16], weights: (i32, i32), out: super::Out<'_>) {
    generic::blend_scalar(top, bottom, weights, out);
}

/// [`super::horizontal`]: the scalar loop (NEON is not needed for the gate on this mode).
pub(crate) fn horizontal(
    line: &[u8],
    columns: &crate::geometry::resize::generic::Columns,
    channels: usize,
    out: &mut [i16],
) {
    generic::horizontal_scalar(line, columns, 0, channels, out);
}
