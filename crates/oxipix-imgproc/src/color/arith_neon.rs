//! NEON form of the `f32` loop of [`super::add_weighted`], equal byte for byte to `round(x * alpha + y * beta
//! + gamma)` in `f32`, with the multiplications and additions rounded one by one.
//!
//! The compiler's loop spends two widenings and a conversion on every vector of four bytes. Here a table lookup
//! puts each byte under the exponent of 2^23, which gives the `f32` `2^23 + x` in one instruction, and one fused
//! multiply-add by `alpha` that subtracts `alpha * 2^23` yields `x * alpha`: the product is exact inside the
//! fused operation and is rounded once, as `x * alpha` is, so no result changes. That is 40 instead of 46 vector
//! operations per 16 bytes.

use crate::bands::OutBuf;
use core::arch::aarch64::*;

/// Weights from which `alpha * 2^23` is no longer finite: [`usable`] leaves them to the scalar loop.
const LARGEST: f32 = (1u128 << 100) as f32;

/// Where in the 32 bytes `(input, [0x4B; 16])` each byte of the four floats of one step comes from: the input
/// byte, two zeros (an index of 32 or more) and byte 0 of the constant, 0x4B, the top byte of 2^23.
const fn lookup(step: usize) -> [u8; 16] {
    let mut idx = [0; 16];
    let mut lane = 0;
    while lane < 4 {
        idx[4 * lane] = (4 * step + lane) as u8;
        idx[4 * lane + 1] = 255;
        idx[4 * lane + 2] = 255;
        idx[4 * lane + 3] = 16;
        lane += 1;
    }
    idx
}

const LOOKUPS: [[u8; 16]; 4] = [lookup(0), lookup(1), lookup(2), lookup(3)];

/// Whether [`blend`] equals the scalar loop for these weights: all finite, and `alpha` and `beta` small enough
/// for `alpha * 2^23` to be finite.
pub(super) fn usable(alpha: f32, beta: f32, gamma: f32) -> bool {
    alpha.abs() <= LARGEST && beta.abs() <= LARGEST && gamma.is_finite()
}

/// The four floats `2^23 + x` of the bytes of a vector.
///
/// # Safety
///
/// NEON must be available, which it is on every `aarch64` target Rust supports.
#[inline(always)]
unsafe fn floats(x: uint8x16_t, lookups: &[uint8x16_t; 4]) -> [float32x4_t; 4] {
    // SAFETY: register arithmetic only.
    unsafe {
        let table = uint8x16x2_t(x, vdupq_n_u8(0x4B));
        lookups.map(|idx| vreinterpretq_f32_u8(vqtbl2q_u8(table, idx)))
    }
}

/// `round(x * alpha + y * beta + gamma)` saturated to a byte, for the first multiple of 16 of the bytes of `out`,
/// and `scalar` for the rest. `ADD` is false when `gamma` is zero, which changes no result.
///
/// Requires [`usable`] weights and inputs as long as `out`.
pub(super) fn blend<'a, const ADD: bool>(
    x: &[u8],
    y: &[u8],
    (alpha, beta, gamma): (f32, f32, f32),
    mut out: OutBuf<'a>,
    scalar: impl Fn(u8, u8) -> u8,
) -> &'a mut [u8] {
    let base = out.as_mut_ptr();
    let mut done = 0;
    // SAFETY: NEON is always there on aarch64; every load reads 16 bytes of an input chunk, every store writes
    // 16 bytes at `done`, which stays below `out.len()` because the chunks are as many as `out.len() / 16`.
    unsafe {
        let lookups = LOOKUPS.map(|idx| vld1q_u8(idx.as_ptr()));
        let (alpha_v, beta_v, gamma_v) =
            (vdupq_n_f32(alpha), vdupq_n_f32(beta), vdupq_n_f32(gamma));
        let (alpha_c, beta_c) = (
            vdupq_n_f32(-(alpha * 8_388_608.0)),
            vdupq_n_f32(-(beta * 8_388_608.0)),
        );
        let chunks = (out.len() / 16).min(x.len() / 16).min(y.len() / 16);
        for (xs, ys) in x.as_chunks::<16>().0[..chunks]
            .iter()
            .zip(&y.as_chunks::<16>().0[..chunks])
        {
            let (fx, fy) = (
                floats(vld1q_u8(xs.as_ptr()), &lookups),
                floats(vld1q_u8(ys.as_ptr()), &lookups),
            );
            let rounded = [0, 1, 2, 3].map(|i| {
                let sum = vaddq_f32(
                    vfmaq_f32(alpha_c, fx[i], alpha_v),
                    vfmaq_f32(beta_c, fy[i], beta_v),
                );
                vcvtaq_s32_f32(if ADD { vaddq_f32(sum, gamma_v) } else { sum })
            });
            let low = vcombine_s16(vqmovn_s32(rounded[0]), vqmovn_s32(rounded[1]));
            let high = vcombine_s16(vqmovn_s32(rounded[2]), vqmovn_s32(rounded[3]));
            vst1q_u8(
                base.add(done),
                vcombine_u8(vqmovun_s16(low), vqmovun_s16(high)),
            );
            done += 16;
        }
        // SAFETY: the loop initialised the first `done` bytes.
        out.assume_prefix_and_fill_tail(done, |rest| rest.zip_from(&x[done..], &y[done..], scalar))
    }
}
