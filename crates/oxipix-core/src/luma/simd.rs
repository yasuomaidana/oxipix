//! Grey rows with AVX2 (chosen at run time) and NEON.
//!
//! The compiler vectorises the plain formula in 32-bit lanes, which takes two to three times as many instructions.
//! Both kernels here take the weighted sum divided by 8, which fits 16 bits, and turn it into the grey level with one
//! rounding multiplication by [`FACTOR`].

#![deny(unsafe_op_in_unsafe_fn)]

use super::rgb_to_luma_u8;
use crate::pixels::{Rgba, simd::planes_from};
use crate::rows::PARALLEL_MIN_ELEMENTS;
use std::mem::MaybeUninit;

/// `n / 125` is `((n * FACTOR + 2^14) >> 15) >> 6` for every `n` up to 31875, the largest weighted sum divided by 8.
#[cfg(any(test, target_arch = "aarch64", target_arch = "x86_64"))]
const FACTOR: i16 = 16777;

/// The grey level of every pixel.
pub(super) fn grey(pixels: &[Rgba]) -> Vec<u8> {
    // SAFETY: `grey_part` writes the grey level of every pixel it gets.
    let [grey] = unsafe {
        planes_from(pixels, PARALLEL_MIN_ELEMENTS, |from, [to]| {
            grey_part(from, to)
        })
    };
    grey
}

/// Writes the grey level of every pixel to `out`, which is as long as `pixels`.
fn grey_part(pixels: &[Rgba], out: &mut [MaybeUninit<u8>]) {
    assert_eq!(pixels.len(), out.len());
    let done = arch::grey(pixels, out);
    for (o, &[r, g, b, _]) in out[done..].iter_mut().zip(&pixels[done..]) {
        o.write(rgb_to_luma_u8(r, g, b));
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod arch {
    use super::*;

    /// No kernel: the plain loop does all the work.
    pub(super) fn grey(_: &[Rgba], _: &mut [MaybeUninit<u8>]) -> usize {
        0
    }
}

#[cfg(target_arch = "x86_64")]
mod arch {
    use super::*;
    use core::arch::x86_64::*;

    /// Pixels per step.
    const STEP: usize = 32;

    /// Writes the grey levels of whole steps where the CPU has AVX2, and returns how many.
    pub(super) fn grey(pixels: &[Rgba], out: &mut [MaybeUninit<u8>]) -> usize {
        // SAFETY: the kernel is only called when the CPU reports AVX2.
        let kernel = || unsafe { grey_avx2(pixels, out) };
        let avx2 = is_x86_feature_detected!("avx2");
        avx2.then(kernel).unwrap_or_default()
    }

    #[target_feature(enable = "avx2")]
    fn grey_avx2(pixels: &[Rgba], out: &mut [MaybeUninit<u8>]) -> usize {
        let (blocks, _) = pixels.as_chunks::<STEP>();
        // The two halves of a 256-bit vector are packed on their own.
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        for (block, to) in blocks.iter().zip(out.as_chunks_mut::<STEP>().0) {
            let (eights, _) = block.as_chunks::<8>();
            let low = sixteen(&eights[0], &eights[1]);
            let high = sixteen(&eights[2], &eights[3]);
            let grey = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(low, high), order);
            // SAFETY: `to` is the 32 bytes written here.
            unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), grey) };
        }
        blocks.len() * STEP
    }

    /// The grey levels of sixteen pixels in 16-bit lanes, packed per half.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn sixteen(first: &[Rgba; 8], second: &[Rgba; 8]) -> __m256i {
        let eighths = _mm256_packus_epi32(eight(first), eight(second));
        _mm256_srli_epi16::<6>(_mm256_mulhrs_epi16(eighths, _mm256_set1_epi16(FACTOR)))
    }

    /// The weighted sums of eight pixels divided by 8, in 32-bit lanes.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn eight(pixels: &[Rgba; 8]) -> __m256i {
        // SAFETY: eight pixels are the 32 bytes read here.
        let bytes = unsafe { _mm256_loadu_si256(pixels.as_ptr().cast()) };
        // Red and blue in the 16-bit lanes of a pixel, then green and alpha.
        let red_blue = _mm256_and_si256(bytes, _mm256_set1_epi16(255));
        let green_alpha = _mm256_srli_epi16::<8>(bytes);
        let sum = _mm256_add_epi32(
            _mm256_madd_epi16(red_blue, _mm256_set1_epi32((114 << 16) | 299)),
            _mm256_madd_epi16(green_alpha, _mm256_set1_epi32(587)),
        );
        _mm256_srli_epi32::<3>(sum)
    }
}

#[cfg(target_arch = "aarch64")]
mod arch {
    use super::*;
    use crate::pixels::{BLOCK, deinterleave};
    use core::arch::aarch64::*;

    /// Writes the grey levels of whole blocks, and returns how many.
    pub(super) fn grey(pixels: &[Rgba], out: &mut [MaybeUninit<u8>]) -> usize {
        let (blocks, _) = pixels.as_chunks::<BLOCK>();
        for (block, to) in blocks.iter().zip(out.as_chunks_mut::<BLOCK>().0) {
            let [r, g, b, _] = deinterleave(block);
            for (half, to) in to.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let part = |plane: &[u8; BLOCK]| plane.as_chunks::<16>().0[half];
                // SAFETY: NEON is part of every aarch64 target of this crate, and `to` is the 16 bytes written here.
                unsafe {
                    vst1q_u8(
                        to.as_mut_ptr().cast(),
                        sixteen(part(&r), part(&g), part(&b)),
                    )
                };
            }
        }
        blocks.len() * BLOCK
    }

    /// The grey levels of sixteen pixels.
    #[inline]
    #[target_feature(enable = "neon")]
    fn sixteen(r: [u8; 16], g: [u8; 16], b: [u8; 16]) -> uint8x16_t {
        // SAFETY: each array is the 16 bytes read here.
        let [r, g, b] = [r, g, b].map(|plane| unsafe { vld1q_u8(plane.as_ptr()) });
        let low = eight(vget_low_u8(r), vget_low_u8(g), vget_low_u8(b));
        let high = eight(vget_high_u8(r), vget_high_u8(g), vget_high_u8(b));
        vshrn_high_n_u16::<6>(vshrn_n_u16::<6>(low), high)
    }

    /// The grey levels of eight pixels times 64.
    ///
    /// The weights are 8 * (37, 73, 14) + (3, 3, 2). The small ones are made of additions, because the server cores
    /// have one multiplier for two adders.
    #[inline]
    #[target_feature(enable = "neon")]
    fn eight(r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) -> uint16x8_t {
        let large = vmlal_u8(vmull_u8(r, vdup_n_u8(37)), g, vdup_n_u8(73));
        let large = vmlal_u8(large, b, vdup_n_u8(14));
        let two = vaddl_u8(r, g);
        let three = vaddw_u8(two, b);
        let small = vaddq_u16(vaddq_u16(three, three), two);
        let eighths = vreinterpretq_s16_u16(vsraq_n_u16::<3>(large, small));
        vreinterpretq_u16_s16(vqrdmulhq_s16(eighths, vdupq_n_s16(FACTOR)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rounding_multiplication_divides_every_sum_by_125() {
        for n in 0..=255_000 / 8 {
            let rounded = (n * i32::from(FACTOR) + (1 << 14)) >> 15;
            assert_eq!(rounded >> 6, n / 125, "{n}");
        }
    }
}
