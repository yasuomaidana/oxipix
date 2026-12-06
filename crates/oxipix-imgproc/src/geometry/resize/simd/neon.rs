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
    // Eight output pixels per step, from 16 source pixels read as `channels` planes.
    let steps = out.len() / channels / 8;
    let (src, dst) = (16 * channels, 8 * channels);
    for (o, (t, b)) in out
        .chunks_exact_mut(dst)
        .zip(top.chunks_exact(src).zip(bottom.chunks_exact(src)))
        .take(steps)
    {
        // SAFETY: `t` and `b` hold the `16 * channels` bytes and `o` the `8 * channels` bytes that the
        // interleaving loads and stores of `channels` planes touch.
        unsafe {
            match channels {
                1 => vst1_u8(
                    o.as_mut_ptr(),
                    average8(vld1q_u8(t.as_ptr()), vld1q_u8(b.as_ptr())),
                ),
                2 => {
                    let (t, b) = (vld2q_u8(t.as_ptr()), vld2q_u8(b.as_ptr()));
                    vst2_u8(
                        o.as_mut_ptr(),
                        uint8x8x2_t(average8(t.0, b.0), average8(t.1, b.1)),
                    );
                }
                3 => {
                    let (t, b) = (vld3q_u8(t.as_ptr()), vld3q_u8(b.as_ptr()));
                    let r = uint8x8x3_t(average8(t.0, b.0), average8(t.1, b.1), average8(t.2, b.2));
                    vst3_u8(o.as_mut_ptr(), r);
                }
                _ => {
                    let (t, b) = (vld4q_u8(t.as_ptr()), vld4q_u8(b.as_ptr()));
                    let r = uint8x8x4_t(
                        average8(t.0, b.0),
                        average8(t.1, b.1),
                        average8(t.2, b.2),
                        average8(t.3, b.3),
                    );
                    vst4_u8(o.as_mut_ptr(), r);
                }
            }
        }
    }
    let done = dst * steps;
    average_scalar(
        &top[2 * done..],
        &bottom[2 * done..],
        channels,
        &mut out[done..],
    );
}

/// `(a[2i] + a[2i + 1] + b[2i] + b[2i + 1] + 2) >> 2` for 8 values `i`.
#[inline(always)]
unsafe fn average8(a: uint8x16_t, b: uint8x16_t) -> uint8x8_t {
    // SAFETY: register arithmetic only.
    unsafe { vrshrn_n_u16::<2>(vpadalq_u8(vpaddlq_u8(a), b)) }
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
                vst2_u8(
                    o,
                    uint8x8x2_t(column::<3, 1, 4>(near, far), column::<1, 3, 4>(near, far)),
                );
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
