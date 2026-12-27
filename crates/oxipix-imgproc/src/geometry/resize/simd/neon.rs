//! NEON versions of the row kernels of the resize.

use super::OutBuf;
use crate::geometry::resize::average_scalar;
use crate::geometry::resize::generic;
use crate::geometry::resize::kleidi::upscale_column;
use core::arch::aarch64::*;

pub(crate) use super::neon_gather::{
    blend_rows, gather_and_blend, gather_pair_and_blend, gather_quad_and_blend, gather_row,
};

/// NEON [`super::average_rows`].
pub(crate) fn average_rows<'a>(
    top: &[u8],
    bottom: &[u8],
    channels: usize,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    match channels {
        1 => average_gray(top, bottom, out),
        2 => average_planes::<Two2>(top, bottom, out),
        3 => average_planes::<Three3>(top, bottom, out),
        _ => average_four(top, bottom, out),
    }
}

/// NEON [`super::average_band`].
pub(crate) fn average_band<'a>(
    src: &[u8],
    stride: usize,
    channels: usize,
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let row_len = stride / 2;
    let rows = out.len() / row_len;
    assert!(out.len() == rows * row_len && src.len() >= 2 * rows * stride);
    let op = out.as_mut_ptr();
    for (y, pair) in src.chunks_exact(2 * stride).take(rows).enumerate() {
        // SAFETY: the row `y` is the `row_len` bytes at `y * row_len` of `out`, which `rows` keeps within it, and
        // no other reference to them exists while `average_rows` writes them.
        let row = unsafe { OutBuf::from_raw_parts_mut(op.add(y * row_len), row_len) };
        average_rows(&pair[..stride], &pair[stride..], channels, row);
    }
    // SAFETY: every row of `out` was written by `average_rows`, which fills the whole row it is given.
    unsafe { out.assume_init() }
}

/// How far ahead of the bytes it reads a shrink by two asks for its source rows, off Apple. The rows of a large
/// picture are read once, from memory that is not in the cache. On the Arm servers measured (Linux hosted
/// runners) asking this far ahead, as OpenCV's kernel (KleidiCV) does, saves 4 to 12 % of a 4K picture; Apple
/// processors fetch far enough ahead by themselves and the same request costs them about 10 %.
#[cfg(not(target_vendor = "apple"))]
const AHEAD: usize = 1024;

/// Asks the cache for the line [`AHEAD`] bytes past `at`.
#[cfg(not(target_vendor = "apple"))]
#[inline(always)]
fn fetch_ahead(at: *const u8) {
    // SAFETY: a prefetch reads nothing and does not fault, whatever the address.
    unsafe {
        core::arch::asm!(
            "prfm pldl1keep, [{at}]",
            at = in(reg) at.wrapping_add(AHEAD),
            options(nostack, preserves_flags, readonly)
        );
    }
}

/// Nothing on Apple processors, which the request above slows down.
#[cfg(target_vendor = "apple")]
#[inline(always)]
fn fetch_ahead(_at: *const u8) {}

/// Thirty-two output pixels per step from 64 source pixels of each row, `half` making eight of them from 16.
///
/// Four loads per row in one instruction and four independent chains keep the memory system busier than
/// half the step did (a quarter faster on four channels, which are bound by it).
#[inline(always)]
fn average_blocks<'a>(
    (top, bottom): (&[u8], &[u8]),
    channels: usize,
    mut out: OutBuf<'a>,
    half: impl Fn(uint8x16_t, uint8x16_t) -> uint8x8_t,
) -> &'a mut [u8] {
    let steps = (out.len() / 32).min(top.len() / 64).min(bottom.len() / 64);
    let (tp, bp, op) = (top.as_ptr(), bottom.as_ptr(), out.as_mut_ptr());
    for i in 0..steps {
        // SAFETY: `steps` bounds the 64 bytes read from each row and the 32 written within `out` (plain pointer
        // arithmetic: the chunk iterators this replaces ran a third slower).
        unsafe {
            fetch_ahead(tp.add(64 * i));
            fetch_ahead(bp.add(64 * i));
            let (t, b) = (vld1q_u8_x4(tp.add(64 * i)), vld1q_u8_x4(bp.add(64 * i)));
            let (a, c) = (
                vcombine_u8(half(t.0, b.0), half(t.1, b.1)),
                vcombine_u8(half(t.2, b.2), half(t.3, b.3)),
            );
            vst1q_u8_x2(op.add(32 * i), uint8x16x2_t(a, c));
        }
    }
    let done = 32 * steps;
    // SAFETY: the loop above initialised the first `done` bytes of `out`.
    unsafe {
        out.assume_prefix_and_fill_tail(done, |rem| {
            average_scalar(&top[2 * done..], &bottom[2 * done..], channels, rem)
        })
    }
}

/// Single-channel rows: neighbouring bytes are the pixels to add.
fn average_gray<'a>(top: &[u8], bottom: &[u8], out: OutBuf<'a>) -> &'a mut [u8] {
    // SAFETY: register arithmetic only.
    average_blocks((top, bottom), 1, out, |a, b| unsafe { average8(a, b) })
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
    /// [`Planes::average`] twice in a row (32 source pixels into 16), with one store for all of the output.
    ///
    /// # Safety
    ///
    /// `t` and `b` must be readable for `32 * CHANNELS` bytes and `o` writable for `16 * CHANNELS`.
    unsafe fn average_wide(t: *const u8, b: *const u8, o: *mut u8);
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

    #[inline(always)]
    unsafe fn average_wide(t: *const u8, b: *const u8, o: *mut u8) {
        // SAFETY: the caller guarantees the extents.
        unsafe {
            let (t, b) = (
                (vld2q_u8(t), vld2q_u8(t.add(32))),
                (vld2q_u8(b), vld2q_u8(b.add(32))),
            );
            let plane = |x: usize| {
                let pick = |v: &uint8x16x2_t| if x == 0 { v.0 } else { v.1 };
                vcombine_u8(
                    average8(pick(&t.0), pick(&b.0)),
                    average8(pick(&t.1), pick(&b.1)),
                )
            };
            vst2q_u8(o, uint8x16x2_t(plane(0), plane(1)));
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

    #[inline(always)]
    unsafe fn average_wide(t: *const u8, b: *const u8, o: *mut u8) {
        // SAFETY: the caller guarantees the extents.
        unsafe {
            let (t, b) = (
                (vld3q_u8(t), vld3q_u8(t.add(48))),
                (vld3q_u8(b), vld3q_u8(b.add(48))),
            );
            let plane = |x: usize| {
                let pick = |v: &uint8x16x3_t| [v.0, v.1, v.2][x];
                vcombine_u8(
                    average8(pick(&t.0), pick(&b.0)),
                    average8(pick(&t.1), pick(&b.1)),
                )
            };
            vst3q_u8(o, uint8x16x3_t(plane(0), plane(1), plane(2)));
        }
    }
}

/// Eight output pixels per step, from 16 source pixels read as planes.
fn average_planes<'a, P: Planes>(top: &[u8], bottom: &[u8], mut out: OutBuf<'a>) -> &'a mut [u8] {
    let (src, dst) = (16 * P::CHANNELS, 8 * P::CHANNELS);
    let steps = (out.len() / dst)
        .min(top.len() / src)
        .min(bottom.len() / src);
    let (tp, bp, op) = (top.as_ptr(), bottom.as_ptr(), out.as_mut_ptr());
    let mut i = 0;
    while i + 2 <= steps {
        // SAFETY: `i + 2 <= steps` keeps the `32 * CHANNELS` bytes read from each row and the `16 * CHANNELS`
        // written within their slices (plain pointer arithmetic: chunk iterators were slower).
        unsafe {
            fetch_ahead(tp.add(i * src));
            fetch_ahead(bp.add(i * src));
            P::average_wide(tp.add(i * src), bp.add(i * src), op.add(i * dst));
        }
        i += 2;
    }
    if i < steps {
        // SAFETY: the last step, `i + 1 == steps`, has its `16 * CHANNELS` bytes in each row.
        unsafe { P::average(tp.add(i * src), bp.add(i * src), op.add(i * dst)) };
    }
    let done = steps * dst;
    // SAFETY: the loop above initialised the first `done` bytes of `out`.
    unsafe {
        out.assume_prefix_and_fill_tail(done, |rem| {
            average_scalar(&top[2 * done..], &bottom[2 * done..], P::CHANNELS, rem)
        })
    }
}

/// Four-channel pixels, eight output pixels per two steps of 16 bytes: the channels stay interleaved (loading
/// them as planes costs more than the arithmetic), and the sums of the rows are split into the two pixels of
/// each pair as 64-bit halves.
fn average_four<'a>(top: &[u8], bottom: &[u8], out: OutBuf<'a>) -> &'a mut [u8] {
    // SAFETY: register arithmetic only.
    average_blocks((top, bottom), 4, out, |a, b| unsafe { average_pairs(a, b) })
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
#[inline(always)]
pub(crate) fn upscale_row<'a>(
    top: &[u8],
    bottom: &[u8],
    weights: (u16, u16),
    factor: usize,
    scratch: &mut [u16],
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let width = top.len();
    if factor != 2 || width < 16 {
        return super::upscale_row_two_pass(top, bottom, weights, factor, scratch, out);
    }
    assert_eq!(out.len(), 2 * width);
    let (w0, w1) = weights;
    // The eight vertical blends at source column `at`.
    assert!(bottom.len() == width);
    let vertical = |at: usize| {
        debug_assert!(at + 8 <= width);
        // SAFETY: every caller passes `at + 8 <= width` (the steps stop at `width - 8`), and both rows hold
        // `width` bytes (asserted above), so the two 8-byte loads are in range.
        unsafe {
            let (t, b) = (
                vld1_u8(top.as_ptr().add(at)),
                vld1_u8(bottom.as_ptr().add(at)),
            );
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
    let pairs = |ahead: uint16x8_t, behind: uint16x8_t, near: uint16x8_t| unsafe {
        let left = vextq_u16::<7>(behind, ahead);
        let two_near = vaddq_u16(near, near);
        let even = vrshrq_n_u16::<4>(vaddq_u16(left, two_near));
        let odd = vrshrq_n_u16::<4>(vaddq_u16(ahead, two_near));
        vreinterpretq_u8_u16(vsliq_n_u16::<8>(even, odd))
    };
    let columns = |ahead: uint16x8_t, behind: uint16x8_t, near: uint16x8_t, o: *mut u8| unsafe {
        vst1q_u8(o, pairs(ahead, behind, near));
    };
    // The sums with the next source of the eight sources `near`, given the eight after them.
    let sums = |near: uint16x8_t, after: uint16x8_t| unsafe {
        vaddq_u16(near, vextq_u16::<1>(near, after))
    };
    // The vertical blend of source `j`, alone.
    let blend = |j: usize| u16::from(top[j]) * w0 + u16::from(bottom[j]) * w1;
    // A `behind` whose last lane is the sum of the sources `j - 1` and `j`.
    let before = |j: usize| unsafe { vdupq_n_u16(blend(j - 1) + blend(j)) };
    let dst = out.as_mut_ptr();
    let mut near = vertical(0);
    // The source before the first is the first itself.
    let mut behind = unsafe { vdupq_n_u16(2 * blend(0)) };
    // Two steps at a time, from running pointers: the stores and loads then need no scaled-index addressing,
    // and the two 16-byte stores are one pair store.
    let (mut t, mut b, mut o) = (top.as_ptr(), bottom.as_ptr(), dst);
    let steps = width / 8 - 1;
    // SAFETY: each step moves the pointers by 8, 8 and 16 bytes; `steps` steps end the loads at `width` of each
    // row and the 16-byte stores at `2 * (width - 8) < 2 * width == out.len()`.
    unsafe {
        let next = |t: &mut *const u8, b: &mut *const u8| {
            *t = t.add(8);
            *b = b.add(8);
            vmlal_u8(
                vmull_u8(vld1_u8(*t), vdup_n_u8(w0 as u8)),
                vld1_u8(*b),
                vdup_n_u8(w1 as u8),
            )
        };
        for _ in 0..steps / 2 {
            let (mid, last) = (next(&mut t, &mut b), next(&mut t, &mut b));
            let (first_ahead, second_ahead) = (sums(near, mid), sums(mid, last));
            let (f, s) = (
                pairs(first_ahead, behind, near),
                pairs(second_ahead, first_ahead, mid),
            );
            vst1q_u8_x2(o, uint8x16x2_t(f, s));
            o = o.add(32);
            (near, behind) = (last, second_ahead);
        }
        if steps % 2 == 1 {
            let after = next(&mut t, &mut b);
            let ahead = sums(near, after);
            vst1q_u8(o, pairs(ahead, behind, near));
            (near, behind) = (after, ahead);
        }
    }
    // The last eight sources: the neighbour of the last one is itself.
    let start = width - 8;
    if !width.is_multiple_of(8) {
        // The whole steps stop short of the last eight sources: the eight before them (overlapping the
        // whole steps) close the gap.
        let (middle, end) = (vertical(start - 8), vertical(start));
        // SAFETY: `2 * start - 16 + 16 == 2 * (width - 8) < 2 * width == out.len()`.
        unsafe {
            columns(
                sums(middle, end),
                before(start - 8),
                middle,
                dst.add(2 * start - 16),
            );
        }
        (near, behind) = (end, before(start));
    }
    // SAFETY: register arithmetic and `2 * start + 16 == 2 * width == out.len()`, so all bytes are written.
    unsafe {
        let repeat = vdupq_laneq_u16::<7>(near);
        columns(sums(near, repeat), behind, near, dst.add(2 * start));
        out.assume_init()
    }
}

/// NEON [`super::upscale_columns`].
pub(crate) fn upscale_columns<'a>(v: &[u16], factor: usize, mut out: OutBuf<'a>) -> &'a mut [u8] {
    // Output `factor * k + factor / 2 + j` blends `v[k]` and `v[k + 1]` with weights `(unit - a, a)`,
    // `a = 2j + 1`. Eight sources `k..k + 8` need `v[k + 8]`.
    let run = v.len().saturating_sub(1) / 8 * 8;
    let start = factor / 2;
    let len = out.len();
    assert!(start + factor * run <= len);
    let dst = out.as_mut_ptr();
    for k in 0..run / 8 {
        let (near, far) = (&v[8 * k..8 * k + 8], &v[8 * k + 1..8 * k + 9]);
        // SAFETY: `near` and `far` are 8 elements each; `start + (8 * k + 8) * factor <= len`.
        unsafe {
            let (near, far) = (vld1q_u16(near.as_ptr()), vld1q_u16(far.as_ptr()));
            let o = dst.add(start + 8 * factor * k);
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
    for i in (0..start).chain(start + factor * run..len) {
        // SAFETY: `i < out.len()` covers every byte outside the SIMD body above.
        unsafe { dst.add(i).write(upscale_column(v, factor, i)) };
    }
    // SAFETY: the loops above wrote every byte in `0..out.len()`.
    unsafe { out.assume_init() }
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

/// NEON [`super::blend_generic`]: `(((b0 * top) >> 16) + ((b1 * bottom) >> 16) + 2) >> 2` saturated to 8 bits.
///
/// The weights are at most 2048 and the rows at most 32640 (the rows of the horizontal pass), so a product is a
/// 32-bit widening multiply by a 16-bit weight, and its shift by 16 is the narrowing shift of the high half.
pub(crate) fn blend_generic<'a>(
    top: &[i16],
    bottom: &[i16],
    (b0, b1): (i32, i32),
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let steps = out.len() / 16;
    let (top, bottom) = (&top[..out.len()], &bottom[..out.len()]);
    let op = out.as_mut_ptr();
    let (w0, w1) = (b0 as i16, b1 as i16);
    // SAFETY (closure): register arithmetic on eight lanes of the two rows.
    let eight = |t: int16x8_t, b: int16x8_t| unsafe {
        let high = |v: int16x8_t, w: i16| {
            vcombine_s16(
                vshrn_n_s32::<16>(vmull_n_s16(vget_low_s16(v), w)),
                vshrn_n_s32::<16>(vmull_high_n_s16(v, w)),
            )
        };
        vqrshrun_n_s16::<2>(vaddq_s16(high(t, w0), high(b, w1)))
    };
    let (tp, bp) = (top.as_ptr(), bottom.as_ptr());
    for i in 0..steps {
        // SAFETY: `steps` keeps the 16 values read from each row and the 16 bytes written within their slices.
        unsafe {
            let (t, b) = (vld1q_s16_x2(tp.add(16 * i)), vld1q_s16_x2(bp.add(16 * i)));
            let r = vcombine_u8(eight(t.0, b.0), eight(t.1, b.1));
            vst1q_u8(op.add(16 * i), r);
        }
    }
    let done = steps * 16;
    // SAFETY: the loop above initialised the first `done` bytes of `out`.
    unsafe {
        out.assume_prefix_and_fill_tail(done, |rem| {
            generic::blend_scalar(&top[done..], &bottom[done..], (b0, b1), rem)
        })
    }
}

/// [`super::horizontal`]: sixteen output elements per step, their sources picked from 64 bytes of the row by two
/// table lookups (see [`generic::Window`]); what the windows do not cover is the scalar loop.
pub(crate) fn horizontal(
    line: &[u8],
    columns: &crate::geometry::resize::generic::Columns,
    channels: usize,
    out: &mut [i16],
) {
    assert!(
        columns.windows.is_empty() || line.len() >= columns.window_line,
        "the row is shorter than the one the windows were made for"
    );
    let step = generic::Columns::advance(channels);
    for (i, window) in columns.windows.iter().enumerate() {
        let to = &mut out[i * step..][..generic::STEP];
        // SAFETY: the window was made for a row of `line.len()` bytes, so `base + 64` bytes are readable (`line`
        // is the row of the resize that built `columns`, as `horizontal`'s caller checked), and `to` holds 16
        // values.
        unsafe { step_window(line, window, to) };
    }
    // Pixels from the first element the windows did not produce (a whole number of pixels by the step).
    let done = columns.windows.len() * step;
    generic::horizontal_scalar(line, columns, done / channels, channels, out);
}

/// One [`generic::Window`] step: `(left * w0 + right * w1) >> 4` for sixteen output elements.
///
/// # Safety
///
/// `line` must hold `window.base + 64` bytes, and `to` 16 values.
#[inline(always)]
unsafe fn step_window(line: &[u8], window: &generic::Window, to: &mut [i16]) {
    // SAFETY: the caller guarantees the extents.
    unsafe {
        let table = vld1q_u8_x4(line.as_ptr().add(window.base as usize));
        let left = vqtbl4q_u8(table, vld1q_u8(window.left.as_ptr()));
        let right = vqtbl4q_u8(table, vld1q_u8(window.right.as_ptr()));
        let (w0, w1) = (
            vld1q_u16_x2(window.first.as_ptr()),
            vld1q_u16_x2(window.second.as_ptr()),
        );
        let mix = |l: uint16x8_t, r: uint16x8_t, w0: uint16x8_t, w1: uint16x8_t| {
            let low = vmlal_u16(
                vmull_u16(vget_low_u16(l), vget_low_u16(w0)),
                vget_low_u16(r),
                vget_low_u16(w1),
            );
            let high = vmlal_high_u16(vmull_high_u16(l, w0), r, w1);
            vreinterpretq_s16_u16(vcombine_u16(vshrn_n_u32::<4>(low), vshrn_n_u32::<4>(high)))
        };
        let low = mix(
            vmovl_u8(vget_low_u8(left)),
            vmovl_u8(vget_low_u8(right)),
            w0.0,
            w1.0,
        );
        let high = mix(vmovl_high_u8(left), vmovl_high_u8(right), w0.1, w1.1);
        vst1q_s16(to.as_mut_ptr(), low);
        vst1q_s16(to.as_mut_ptr().add(8), high);
    }
}
