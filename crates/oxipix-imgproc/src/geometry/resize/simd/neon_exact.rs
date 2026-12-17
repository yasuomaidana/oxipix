//! NEON code of the exact resize: the vertical blend of two source rows and the gather of the columns.

use super::OutBuf;
use crate::geometry::resize::exact::{BLOCK, Columns, horizontal_scalar};
use core::arch::aarch64::*;

/// NEON [`crate::geometry::resize::exact::vertical_scalar`] (`weight <= 256`, equal lengths).
pub(crate) fn vertical(top: &[u8], bottom: &[u8], weight: u16, out: &mut [u16]) {
    let (w0, w1) = (256 - weight, weight);
    let blocks = out.len() / 16;
    for ((o, t), b) in out
        .chunks_exact_mut(16)
        .zip(top.chunks_exact(16))
        .zip(bottom.chunks_exact(16))
    {
        // SAFETY: `t` and `b` hold 16 bytes and `o` 16 `u16` values; the products fit 16 bits (`255 * 256`).
        unsafe {
            let (t, b) = (vld1q_u8(t.as_ptr()), vld1q_u8(b.as_ptr()));
            let blend = |t: uint8x8_t, b: uint8x8_t| {
                vmlaq_n_u16(vmulq_n_u16(vmovl_u8(t), w0), vmovl_u8(b), w1)
            };
            vst1q_u16(o.as_mut_ptr(), blend(vget_low_u8(t), vget_low_u8(b)));
            vst1q_u16(
                o.as_mut_ptr().add(8),
                blend(vget_high_u8(t), vget_high_u8(b)),
            );
        }
    }
    let done = blocks * 16;
    for ((o, &a), &b) in out[done..]
        .iter_mut()
        .zip(&top[done..])
        .zip(&bottom[done..])
    {
        *o = u16::from(a) * w0 + u16::from(b) * w1;
    }
}

/// NEON [`horizontal_scalar`]: eight output elements per step, their sources picked from a window of the
/// blended row by two table lookups (see [`Block`]); a row whose blocks do not fit windows runs the scalar code.
pub(crate) fn horizontal<'a>(v: &[u16], columns: &Columns, mut out: OutBuf<'a>) -> &'a mut [u8] {
    let Some(blocks) = &columns.blocks else {
        return horizontal_scalar(v, columns, 0, out);
    };
    let op = out.as_mut_ptr();
    for (i, (block, weight)) in blocks
        .iter()
        .zip(columns.weight.as_chunks::<BLOCK>().0)
        .enumerate()
    {
        // SAFETY: the caller checked that `v` holds `columns.reach()` elements, which includes the whole window
        // of every block, and `op.add(8 * i)` has eight writable bytes within `out`.
        unsafe {
            let window = vld1q_u16_x4(v.as_ptr().add(block.base as usize));
            let table = uint8x16x4_t(
                vreinterpretq_u8_u16(window.0),
                vreinterpretq_u8_u16(window.1),
                vreinterpretq_u8_u16(window.2),
                vreinterpretq_u8_u16(window.3),
            );
            let a = vreinterpretq_u16_u8(vqtbl4q_u8(table, vld1q_u8(block.first.as_ptr())));
            let b = vreinterpretq_u16_u8(vqtbl4q_u8(table, vld1q_u8(block.second.as_ptr())));
            let w1 = vld1q_u16(weight.as_ptr());
            let w0 = vsubq_u16(vdupq_n_u16(256), w1);
            let low = vmlal_u16(
                vmull_u16(vget_low_u16(a), vget_low_u16(w0)),
                vget_low_u16(b),
                vget_low_u16(w1),
            );
            let high = vmlal_high_u16(vmull_high_u16(a, w0), b, w1);
            let narrow = vcombine_u16(vrshrn_n_u32::<16>(low), vrshrn_n_u32::<16>(high));
            vst1_u8(op.add(BLOCK * i), vmovn_u16(narrow));
        }
    }
    let done = blocks.len() * BLOCK;
    // SAFETY: the loop above initialised the first `done` bytes of `out`.
    unsafe { out.assume_prefix_and_fill_tail(done, |rem| horizontal_scalar(v, columns, done, rem)) }
}
