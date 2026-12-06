//! NEON versions of the row kernels of the resize.

use crate::geometry::resize::average_scalar;
use crate::geometry::resize::generic;
use crate::geometry::resize::kleidi::{blend_scalar, loose_block, upscale_column};
use crate::geometry::resize::plan::{Plan, Segment, Table};
use core::arch::aarch64::*;

/// How a block looks its bytes up in a window of source bytes.
trait Window {
    /// Bytes in the window.
    const BYTES: usize;
    /// The bytes of the window at `window` selected by `index` (an index outside the window reads 0).
    ///
    /// # Safety
    ///
    /// `window` must point to as many readable bytes as the window has (16, 32 or 48).
    unsafe fn lookup(window: *const u8, index: uint8x16_t) -> uint8x16_t;
}

/// A window of one register.
struct One;
/// A window of two registers.
struct Two;
/// A window of three registers.
struct Three;

impl Window for One {
    const BYTES: usize = 16;
    #[inline(always)]
    unsafe fn lookup(window: *const u8, index: uint8x16_t) -> uint8x16_t {
        // SAFETY: the caller guarantees 16 readable bytes.
        unsafe { vqtbl1q_u8(vld1q_u8(window), index) }
    }
}

impl Window for Two {
    const BYTES: usize = 32;
    #[inline(always)]
    unsafe fn lookup(window: *const u8, index: uint8x16_t) -> uint8x16_t {
        // SAFETY: the caller guarantees 32 readable bytes.
        unsafe {
            vqtbl2q_u8(
                uint8x16x2_t(vld1q_u8(window), vld1q_u8(window.add(16))),
                index,
            )
        }
    }
}

impl Window for Three {
    const BYTES: usize = 48;
    #[inline(always)]
    unsafe fn lookup(window: *const u8, index: uint8x16_t) -> uint8x16_t {
        // SAFETY: the caller guarantees 48 readable bytes.
        unsafe {
            let w = uint8x16x3_t(
                vld1q_u8(window),
                vld1q_u8(window.add(16)),
                vld1q_u8(window.add(32)),
            );
            vqtbl3q_u8(w, index)
        }
    }
}

/// How a block's result is stored.
trait Store {
    /// Bytes stored.
    const BYTES: usize;
    /// Writes the leading bytes of `v` to `out`.
    ///
    /// # Safety
    ///
    /// `out` must be valid for writing the block's bytes (16 or 8).
    unsafe fn store(out: *mut u8, v: uint8x16_t);
}

/// A block of 16 bytes.
struct Sixteen;
/// A block of 8 bytes.
struct Eight;

impl Store for Sixteen {
    const BYTES: usize = 16;
    #[inline(always)]
    unsafe fn store(out: *mut u8, v: uint8x16_t) {
        // SAFETY: the caller guarantees 16 writable bytes.
        unsafe { vst1q_u8(out, v) }
    }
}

impl Store for Eight {
    const BYTES: usize = 8;
    #[inline(always)]
    unsafe fn store(out: *mut u8, v: uint8x16_t) {
        // SAFETY: the caller guarantees 8 writable bytes.
        unsafe { vst1_u8(out, vget_low_u8(v)) }
    }
}

/// NEON [`super::gather_row`].
pub(crate) fn gather_row(row: &[u8], plan: &Plan, out: &mut [u8]) {
    for segment in &plan.segments {
        match segment {
            Segment::Loose(block) => loose_block(row, block, out),
            Segment::Tables {
                regs: 1,
                len: 16,
                tables,
            } => tables_run::<One, Sixteen>(row, tables, out),
            Segment::Tables {
                regs: 2,
                len: 16,
                tables,
            } => tables_run::<Two, Sixteen>(row, tables, out),
            Segment::Tables {
                regs: 3,
                len: 16,
                tables,
            } => tables_run::<Three, Sixteen>(row, tables, out),
            Segment::Tables {
                regs: 1, tables, ..
            } => tables_run::<One, Eight>(row, tables, out),
            Segment::Tables { tables, .. } => tables_run::<Two, Eight>(row, tables, out),
        }
    }
}

/// The blocks `tables`, each a lookup in a window of type `W` stored as `S`.
fn tables_run<W: Window, S: Store>(row: &[u8], tables: &[Table], out: &mut [u8]) {
    for table in tables {
        let base = table.base as usize;
        let window = &row[base..base + W::BYTES];
        let start = table.out as usize;
        let bytes = &mut out[start..start + S::BYTES];
        // SAFETY: `window` and `bytes` are slices of exactly the extents read and written; the index and
        // weight arrays of a table hold 16 elements each.
        unsafe {
            let weights = table.weight.as_ptr();
            let left = W::lookup(window.as_ptr(), vld1q_u8(table.left.as_ptr()));
            let right = W::lookup(window.as_ptr(), vld1q_u8(table.right.as_ptr()));
            let result = lerp16(
                left,
                right,
                vld1q_s16(weights.cast()),
                vld1q_s16(weights.add(8).cast()),
            );
            S::store(bytes.as_mut_ptr(), result);
        }
    }
}

/// `a + (((b - a) * w + 16384) >> 15)` on 16 bytes, with the weights of the low and high 8 bytes.
#[inline(always)]
unsafe fn lerp16(a: uint8x16_t, b: uint8x16_t, w_lo: int16x8_t, w_hi: int16x8_t) -> uint8x16_t {
    // SAFETY: register arithmetic only; NEON is part of the aarch64 baseline.
    unsafe {
        let d_lo = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(b), vget_low_u8(a)));
        let d_hi = vreinterpretq_s16_u16(vsubl_high_u8(b, a));
        // vqrdmulh computes (2 * x * y + 2^15) >> 16, which is (x * y + 2^14) >> 15 for these ranges.
        let r_lo = vreinterpretq_u16_s16(vqrdmulhq_s16(d_lo, w_lo));
        let r_hi = vreinterpretq_u16_s16(vqrdmulhq_s16(d_hi, w_hi));
        let lo = vaddw_u8(r_lo, vget_low_u8(a));
        let hi = vaddw_high_u8(r_hi, a);
        vcombine_u8(vmovn_u16(lo), vmovn_u16(hi))
    }
}

/// NEON [`super::blend_rows`].
pub(crate) fn blend_rows(a: &[u8], b: &[u8], w: u16, out: &mut [u8]) {
    let len = out.len().min(a.len()).min(b.len());
    let vector_len = len / 16 * 16;
    let weight = i16::try_from(w).unwrap_or(i16::MAX);
    for ((a, b), out) in a[..vector_len]
        .as_chunks::<16>()
        .0
        .iter()
        .zip(b[..vector_len].as_chunks::<16>().0)
        .zip(out[..vector_len].as_chunks_mut::<16>().0)
    {
        // SAFETY: each chunk is a reference to 16 bytes, which is what is loaded and stored.
        unsafe {
            let w = vdupq_n_s16(weight);
            vst1q_u8(
                out.as_mut_ptr(),
                lerp16(vld1q_u8(a.as_ptr()), vld1q_u8(b.as_ptr()), w, w),
            );
        }
    }
    blend_scalar(
        &a[vector_len..len],
        &b[vector_len..len],
        w,
        &mut out[vector_len..len],
    );
}

/// NEON [`super::average_rows`].
pub(crate) fn average_rows(top: &[u8], bottom: &[u8], channels: usize, out: &mut [u8]) {
    match channels {
        1 => average_gray(top, bottom, out),
        2 => average_planes::<Two2>(top, bottom, out),
        3 => average_planes::<Three3>(top, bottom, out),
        _ => {
            static H: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *H.get_or_init(|| std::env::var("OXI_H64").is_ok()) { average_four64(top, bottom, out) } else { average_four(top, bottom, out) }
        }
    }
}

/// Sixteen output pixels per step from 32 source pixels of each row.
fn average_gray(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 32, 16>((top, bottom), out) {
        // SAFETY: `t` and `b` are 32 bytes and `o` 16: the extents of the loads and the store.
        unsafe {
            let lo = average8(vld1q_u8(t.as_ptr()), vld1q_u8(b.as_ptr()));
            let hi = average8(vld1q_u8(t.as_ptr().add(16)), vld1q_u8(b.as_ptr().add(16)));
            vst1q_u8(o.as_mut_ptr(), vcombine_u8(lo, hi));
        }
        done += 16;
    }
    average_scalar(&top[2 * done..], &bottom[2 * done..], 1, &mut out[done..]);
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
fn average_planes<P: Planes>(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    let (src, dst) = (16 * P::CHANNELS, 8 * P::CHANNELS);
    let mut done = 0;
    for (o, (t, b)) in out
        .chunks_exact_mut(dst)
        .zip(top.chunks_exact(src).zip(bottom.chunks_exact(src)))
    {
        // SAFETY: `t` and `b` hold `16 * CHANNELS` bytes and `o` `8 * CHANNELS`.
        unsafe { P::average(t.as_ptr(), b.as_ptr(), o.as_mut_ptr()) };
        done += dst;
    }
    average_scalar(
        &top[2 * done..],
        &bottom[2 * done..],
        P::CHANNELS,
        &mut out[done..],
    );
}

/// Four-channel pixels, eight output pixels per two steps of 16 bytes: the channels stay interleaved (loading
/// them as planes costs more than the arithmetic), and the sums of the rows are split into the two pixels of
/// each pair as 64-bit halves.
fn average_four(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 32, 16>((top, bottom), out) {
        // SAFETY: `t` and `b` are 32 bytes and `o` 16: the extents of the loads and the store.
        unsafe {
            let first = average_pairs(vld1q_u8(t.as_ptr()), vld1q_u8(b.as_ptr()));
            let second = average_pairs(vld1q_u8(t.as_ptr().add(16)), vld1q_u8(b.as_ptr().add(16)));
            vst1q_u8(o.as_mut_ptr(), vcombine_u8(first, second));
        }
        done += 16;
    }
    average_scalar(&top[2 * done..], &bottom[2 * done..], 4, &mut out[done..]);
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
    out: &mut [u8],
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
    // SAFETY: register arithmetic and the 16-byte store to `o`, whose extent the callers give.
    let columns = |near: uint16x8_t, far: uint16x8_t, o: *mut u8| unsafe {
        // `3 * near + far` is `near + far + 2 * near`, and the rounding shift adds the 8.
        let sum = vaddq_u16(near, far);
        let even = vrshrq_n_u16::<4>(vmlaq_n_u16(sum, near, 2));
        let odd = vrshrq_n_u16::<4>(vmlaq_n_u16(sum, far, 2));
        // Each output pair is one 16-bit lane: the even byte low, the odd one inserted above it.
        vst1q_u8(o, vreinterpretq_u8_u16(vsliq_n_u16::<8>(even, odd)));
    };
    let mut near = vertical(0);
    for (k, o) in out[1..]
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .take(width / 8 - 1)
        .enumerate()
    {
        let after = vertical(8 * k + 8);
        // SAFETY: `o` holds the 16 bytes stored; the extract is register arithmetic.
        unsafe { columns(near, vextq_u16::<1>(near, after), o.as_mut_ptr().cast()) };
        near = after;
    }
    // The last eight sources: the neighbour of the last one is itself.
    let (start, mut last) = (width - 8, [0u8; 16]);
    let end = vertical(start);
    if !width.is_multiple_of(8) {
        // The whole steps stop short of the last eight sources: the eight before them (overlapping the
        // whole steps) close the gap.
        let before = vertical(start - 8);
        let o = &mut out[2 * start - 15..][..16];
        // SAFETY: `o` holds the 16 bytes stored; the extract is register arithmetic.
        unsafe { columns(before, vextq_u16::<1>(before, end), o.as_mut_ptr()) };
    }
    // SAFETY: register arithmetic; `last` holds the 16 bytes stored.
    unsafe {
        let repeat = vdupq_laneq_u16::<7>(end);
        columns(end, vextq_u16::<1>(end, repeat), last.as_mut_ptr());
    }
    out[2 * start + 1..2 * width].copy_from_slice(&last[..15]);
    out[0] = upscale_column(&[u16::from(top[0]) * w0 + u16::from(bottom[0]) * w1], 2, 0);
}

/// NEON [`super::upscale_columns`].
pub(crate) fn upscale_columns(v: &[u16], factor: usize, out: &mut [u8]) {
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
            let o = chunk.as_mut_ptr();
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
        out[i] = upscale_column(v, factor, i);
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
pub(crate) fn blend_generic(top: &[i16], bottom: &[i16], weights: (i32, i32), out: &mut [u8]) {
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

fn average_four64(top: &[u8], bottom: &[u8], out: &mut [u8]) {
    let mut done = 0;
    for (o, t, b) in super::blocks::<_, 64, 32>((top, bottom), out) {
        // SAFETY: `t` and `b` are 64 bytes and `o` 32.
        unsafe {
            let (t, b) = (vld1q_u8_x4(t.as_ptr()), vld1q_u8_x4(b.as_ptr()));
            let r0 = average_pairs(t.0, b.0);
            let r1 = average_pairs(t.1, b.1);
            let r2 = average_pairs(t.2, b.2);
            let r3 = average_pairs(t.3, b.3);
            vst1q_u8_x2(o.as_mut_ptr(), uint8x16x2_t(vcombine_u8(r0, r1), vcombine_u8(r2, r3)));
        }
        done += 32;
    }
    average_scalar(&top[2 * done..], &bottom[2 * done..], 4, &mut out[done..]);
}
