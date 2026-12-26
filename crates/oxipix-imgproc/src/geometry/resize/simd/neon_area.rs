//! NEON averages of 4x4 blocks and of short spans, for [`crate::geometry::resize::resize_area`].

use super::OutBuf;
use crate::geometry::resize::area::Group;
use core::arch::aarch64::*;

/// Source rows of a block.
const ROWS: usize = 4;

/// The output rows of `out` from blocks of four by four source pixels of one or four channels. `stride` is the
/// length of a source row, `scalar` averages the source bytes from `4 * done` on of one row of blocks into the rest
/// of its output row.
pub(crate) fn quarter_band<'a>(
    src: &[u8],
    stride: usize,
    channels: usize,
    mut out: OutBuf<'a>,
    mut scalar: impl for<'b> FnMut(&[u8], usize, OutBuf<'b>) -> &'b mut [u8],
) -> &'a mut [u8] {
    assert!(matches!(channels, 1 | 4) && stride.is_multiple_of(ROWS * channels));
    let row_len = stride / ROWS;
    let rows = out.len() / row_len;
    assert!(out.len() == rows * row_len && src.len() >= ROWS * rows * stride);
    let base = out.as_mut_ptr();
    for (y, block) in src.chunks_exact(ROWS * stride).take(rows).enumerate() {
        // SAFETY: row `y` is `row_len` bytes of `out`, and nothing else refers to them during the iteration.
        let mut row = unsafe { OutBuf::from_raw_parts_mut(base.add(y * row_len), row_len) };
        let (from, to) = (block.as_ptr(), row.as_mut_ptr());
        let lines = std::array::from_fn(|k| from.wrapping_add(k * stride));
        let done = row_len / 16 * 16;
        for at in (0..done).step_by(16) {
            // SAFETY: `at + 16 <= row_len`, so the 64 bytes at `4 * at` are inside every source row and the 16 at
            // `at` inside the output row.
            unsafe {
                let sums = if channels == 1 {
                    gray(lines, ROWS * at)
                } else {
                    rgba(lines, ROWS * at)
                };
                vst1q_u8(to.add(at), sixteenth(sums));
            }
        }
        // SAFETY: the loop initialised the first `done` bytes of the row.
        unsafe { row.assume_prefix_and_fill_tail(done, |rest| scalar(block, done, rest)) };
    }
    // SAFETY: every row of `out` was filled above.
    unsafe { out.assume_init() }
}

/// The sums of 16 blocks of bytes, from the 64 bytes at `at` of every row.
///
/// # Safety
///
/// Every row must be readable for `at + 64` bytes.
#[inline(always)]
unsafe fn gray(rows: [*const u8; ROWS], at: usize) -> [uint16x8_t; 2] {
    // SAFETY: the caller's contract; NEON is part of the arm64 baseline.
    unsafe {
        let [a, b, c, d] = rows.map(|row| vld1q_u8_x4(row.add(at)));
        let column = |a, b, c, d| vpadalq_u8(vpadalq_u8(vpadalq_u8(vpaddlq_u8(a), b), c), d);
        [
            vpaddq_u16(column(a.0, b.0, c.0, d.0), column(a.1, b.1, c.1, d.1)),
            vpaddq_u16(column(a.2, b.2, c.2, d.2), column(a.3, b.3, c.3, d.3)),
        ]
    }
}

/// The sums of 4 blocks of four-byte pixels, from the 64 bytes at `at` of every row.
///
/// # Safety
///
/// Every row must be readable for `at + 64` bytes.
#[inline(always)]
unsafe fn rgba(rows: [*const u8; ROWS], at: usize) -> [uint16x8_t; 2] {
    // SAFETY: the caller's contract; NEON is part of the arm64 baseline.
    unsafe {
        let [a, b, c, d] = rows.map(|row| vld1q_u8_x4(row.add(at)));
        // No 16-bit sum leaves its lane, so four of them, a pixel, add up as one 64-bit number. Written that way
        // both halves of a register are added by one instruction and the widening ones are not chained.
        let block = |a, b, c, d| {
            let low = pixels(
                vaddl_u8(vget_low_u8(a), vget_low_u8(b)),
                vaddl_u8(vget_low_u8(c), vget_low_u8(d)),
            );
            let high = pixels(vaddl_high_u8(a, b), vaddl_high_u8(c, d));
            vaddq_u64(low, high)
        };
        let pair = |x, y| vreinterpretq_u16_u64(vpaddq_u64(x, y));
        [
            pair(block(a.0, b.0, c.0, d.0), block(a.1, b.1, c.1, d.1)),
            pair(block(a.2, b.2, c.2, d.2), block(a.3, b.3, c.3, d.3)),
        ]
    }
}

/// The sums of two registers of two pixels, each pixel as one 64-bit number.
#[inline(always)]
fn pixels(a: uint16x8_t, b: uint16x8_t) -> uint64x2_t {
    // SAFETY: register arithmetic only; NEON is part of the arm64 baseline.
    unsafe { vaddq_u64(vreinterpretq_u64_u16(a), vreinterpretq_u64_u16(b)) }
}

/// The sums divided by 16, halves to even: 8 is added before the shift where the quotient is odd, 7 where it is even.
#[inline(always)]
fn sixteenth(sums: [uint16x8_t; 2]) -> uint8x16_t {
    // SAFETY: register arithmetic only; NEON is part of the arm64 baseline.
    unsafe {
        let [low, high] = sums.map(|sum| {
            // All ones, which is minus one, where the quotient is odd.
            let odd = vtstq_u16(sum, vdupq_n_u16(16));
            vaddq_u16(vsubq_u16(sum, odd), vdupq_n_u16(7))
        });
        vshrn_high_n_u16::<4>(vshrn_n_u16::<4>(low), high)
    }
}

/// Source pixels that one table lookup reads.
const WINDOW: usize = 16;

/// Table lookups that spread the first pixels of the spans of a group over the lanes of a vector, then their second
/// ones... Bytes that an index past the table leaves at zero make every lane a 32-bit number.
pub(crate) struct Picks<const N: usize>([[u8; WINDOW]; N]);

impl<const N: usize> Picks<N> {
    pub(crate) fn new(group: &Group<N>) -> Self {
        let mut picks = [[u8::MAX; WINDOW]; N];
        for (k, pick) in picks.iter_mut().enumerate() {
            for (lane, first) in group.firsts.iter().enumerate() {
                let index = first - group.firsts[0] + k;
                assert!(index < WINDOW, "four spans of four pixels fit the table");
                pick[4 * lane] = index as u8;
            }
        }
        Self(picks)
    }
}

/// The weighted means of the spans of `groups` over a row of one channel, as far as whole windows can be read from
/// `line`. Returns the number of groups done, each of which gave four values of `out`.
pub(crate) fn shrink_groups<const N: usize>(
    line: &[u8],
    groups: &[Group<N>],
    picks: &[Picks<N>],
    out: &mut [f32],
) -> usize {
    let mut done = 0;
    for ((means, group), picks) in out.as_chunks_mut::<4>().0.iter_mut().zip(groups).zip(picks) {
        let Some(window) = line[group.firsts[0]..].first_chunk::<WINDOW>() else {
            break;
        };
        // SAFETY: the window, the table indices and the weights are arrays of the 16 bytes read, and `means` of the
        // 16 written; NEON is part of the arm64 baseline.
        unsafe {
            let window = vld1q_u8(window.as_ptr());
            let mut sums = vdupq_n_f32(0.0);
            for (pick, weights) in picks.0.iter().zip(&group.weights) {
                let values = vqtbl1q_u8(window, vld1q_u8(pick.as_ptr()));
                let values = vcvtq_f32_u32(vreinterpretq_u32_u8(values));
                // Two roundings, as OpenCV has on x86_64: no fused multiply-add.
                sums = vaddq_f32(sums, vmulq_f32(values, vld1q_f32(weights.as_ptr())));
            }
            vst1q_f32(means.as_mut_ptr(), sums);
        }
        done += 1;
    }
    done
}
