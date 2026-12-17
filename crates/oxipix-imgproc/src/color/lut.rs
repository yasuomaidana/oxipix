//! Table lookup of 8-bit pictures (`cv::LUT`), the apply step of `equalizeHist`.
//!
//! On AArch64 sixteen pixels are looked up per step with four `tbl` instructions over the 256-byte table held in
//! sixteen registers; elsewhere the lookup is one load per pixel.

use crate::bands::OutBuf;

/// `out[i] = table[src[i]]` for every byte of `src`; `out` is as long as `src`.
pub(crate) fn apply<'a>(src: &[u8], table: &[u8; 256], out: OutBuf<'a>) -> &'a mut [u8] {
    assert_eq!(src.len(), out.len());
    #[cfg(target_arch = "aarch64")]
    {
        neon::apply(src, table, out)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        scalar(src, table, out)
    }
}

/// The lookup of every byte on its own.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
fn scalar<'a>(src: &[u8], table: &[u8; 256], out: OutBuf<'a>) -> &'a mut [u8] {
    out.zip_from(src, src, |p, _| table[usize::from(p)])
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{OutBuf, scalar};
    use core::arch::aarch64::*;

    /// Pixels looked up by one step of the loop (two vectors, so that two chains of `tbl` run side by side).
    const STEP: usize = 32;

    /// The four 64-byte quarters of the table, as `tbl` operands.
    fn quarters(table: &[u8; 256]) -> [uint8x16x4_t; 4] {
        let part = |i: usize| {
            // SAFETY: `table[i * 64..]` holds the 64 bytes that the load reads.
            unsafe { vld1q_u8_x4(table[i * 64..].as_ptr()) }
        };
        [part(0), part(1), part(2), part(3)]
    }

    /// The table entries of sixteen pixels: each quarter answers the indices in its range and gives 0 elsewhere
    /// (`tbl` returns 0 for an index past its 64 bytes, and the subtraction wraps the other ranges there).
    #[inline(always)]
    fn lookup(quarter: &[uint8x16x4_t; 4], index: uint8x16_t) -> uint8x16_t {
        // SAFETY: NEON is part of every AArch64 target, and these are register operations.
        unsafe {
            let at = |q: usize, base: u8| vqtbl4q_u8(quarter[q], vsubq_u8(index, vdupq_n_u8(base)));
            vorrq_u8(
                vorrq_u8(at(0, 0), at(1, 64)),
                vorrq_u8(at(2, 128), at(3, 192)),
            )
        }
    }

    pub(super) fn apply<'a>(src: &[u8], table: &[u8; 256], mut out: OutBuf<'a>) -> &'a mut [u8] {
        let quarter = quarters(table);
        let done = src.len() / STEP * STEP;
        let target = out.as_mut_ptr();
        for (i, block) in src.as_chunks::<STEP>().0.iter().enumerate() {
            // SAFETY: `block` is 32 bytes, and `target[i * 32..][..32]` lies within `out` (`done <= out.len()`).
            unsafe {
                let pixels = vld1q_u8_x2(block.as_ptr());
                let looked = uint8x16x2_t(lookup(&quarter, pixels.0), lookup(&quarter, pixels.1));
                vst1q_u8_x2(target.add(i * STEP), looked);
            }
        }
        let rest = &src[done..];
        // SAFETY: the first `done` bytes of `out` were written by the loop above.
        unsafe { out.assume_prefix_and_fill_tail(done, |tail| scalar(rest, table, tail)) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bands::filled;
    use rstest::rstest;

    #[rstest]
    #[case(0)]
    #[case(1)]
    #[case(15)]
    #[case(32)]
    #[case(33)]
    #[case(1000)]
    fn every_byte_goes_through_the_table(#[case] len: usize) {
        let table: [u8; 256] = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(11));
        let src: Vec<u8> = (0..len).map(|i| (i * 7 % 256) as u8).collect();
        let out = filled(len, |buf| apply(&src, &table, buf));
        let expected: Vec<u8> = src.iter().map(|p| table[usize::from(*p)]).collect();
        assert_eq!(out, expected);
    }

    #[test]
    fn all_256_indices_find_their_entry() {
        let table: [u8; 256] = std::array::from_fn(|i| 255 - i as u8);
        let src: Vec<u8> = (0..=255).collect();
        let out = filled(256, |buf| apply(&src, &table, buf));
        assert_eq!(out, table);
    }
}
