//! NEON averages of 4x4 blocks, for [`crate::geometry::resize::resize_area`].

use super::OutBuf;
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
        // Both halves of a register are two pixels of the same block.
        let block = |a, b, c, d| {
            let first = vaddq_u16(
                vaddl_u8(vget_low_u8(a), vget_low_u8(b)),
                vaddl_u8(vget_low_u8(c), vget_low_u8(d)),
            );
            let second = vaddq_u16(vaddl_high_u8(a, b), vaddl_high_u8(c, d));
            vreinterpretq_u64_u16(vaddq_u16(first, second))
        };
        let pair = |x, y| {
            vaddq_u16(
                vreinterpretq_u16_u64(vzip1q_u64(x, y)),
                vreinterpretq_u16_u64(vzip2q_u64(x, y)),
            )
        };
        [
            pair(block(a.0, b.0, c.0, d.0), block(a.1, b.1, c.1, d.1)),
            pair(block(a.2, b.2, c.2, d.2), block(a.3, b.3, c.3, d.3)),
        ]
    }
}

/// The sums divided by 16, halves to even: 8 is added before the shift where the quotient is odd, 7 where it is even.
#[inline(always)]
fn sixteenth(sums: [uint16x8_t; 2]) -> uint8x16_t {
    // SAFETY: register arithmetic only; NEON is part of the arm64 baseline.
    unsafe {
        let [low, high] = sums.map(|sum| {
            let odd = vandq_u16(vshrq_n_u16::<4>(sum), vdupq_n_u16(1));
            vaddq_u16(vaddq_u16(sum, odd), vdupq_n_u16(7))
        });
        vshrn_high_n_u16::<4>(vshrn_n_u16::<4>(low), high)
    }
}
