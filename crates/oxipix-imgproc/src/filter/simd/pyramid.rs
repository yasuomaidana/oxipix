//! The horizontal, decimating pass of `pyr_down`.
//!
//! The compiler vectorises the scalar loop poorly because it has to separate both the channels and the even
//! from the odd pixels. NEON's structure loads do the former, `uzp` the latter. A four-channel pixel of
//! sums is 64 bits, so there a 64-bit `zip` separates even from odd pixels and keeps the channels together.

/// Writes a prefix of the output pixels of one row and returns how many; the caller computes the others.
///
/// Output pixel `x` is `[1 4 6 4 1]` over pixels `2x..2x + 5` of `sums` (`C` lanes per pixel), plus 128,
/// divided by 256. The weighted sum plus 128 must fit in 16 bits.
#[cfg(target_arch = "aarch64")]
pub(in crate::filter) fn horizontal<const C: usize>(sums: &[u16], out: &mut [u8]) -> usize {
    // SAFETY: NEON is part of the aarch64 baseline of every Rust target with `std`.
    unsafe {
        if C == 4 {
            neon::horizontal_rgba(sums, out)
        } else {
            neon::horizontal::<C>(sums, out)
        }
    }
}

/// No explicit SIMD on this architecture: the scalar code does every pixel.
#[cfg(not(target_arch = "aarch64"))]
pub(in crate::filter) fn horizontal<const C: usize>(_sums: &[u16], _out: &mut [u8]) -> usize {
    0
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// Output pixels per step.
    const STEP: usize = 8;

    /// Eight pixels of `C` interleaved lanes, one vector per channel.
    #[inline]
    #[target_feature(enable = "neon")]
    fn load<const C: usize>(src: &[u16]) -> [uint16x8_t; C] {
        let src = &src[..STEP * C];
        let p = src.as_ptr();
        let mut out = [vdupq_n_u16(0); C];
        // SAFETY: `src` holds exactly `8 * C` elements, which is what each load reads for its `C`; NEON
        // loads have no alignment requirement beyond that of `u16`.
        unsafe {
            match C {
                1 => out[0] = vld1q_u16(p),
                2 => {
                    let v = vld2q_u16(p);
                    out.copy_from_slice(&[v.0, v.1][..C]);
                }
                3 => {
                    let v = vld3q_u16(p);
                    out.copy_from_slice(&[v.0, v.1, v.2][..C]);
                }
                _ => unreachable!("four channels use `horizontal_rgba`"),
            }
        }
        out
    }

    /// Stores eight pixels of `C` channels, interleaving them.
    #[inline]
    #[target_feature(enable = "neon")]
    fn store<const C: usize>(dst: &mut [u8], v: [uint8x8_t; C]) {
        let dst = &mut dst[..STEP * C];
        let p = dst.as_mut_ptr();
        // SAFETY: `dst` holds exactly `8 * C` bytes, which is what each store writes for its `C`; the
        // indices into `v` are below `C` in the arm that is taken (and wrap, so they never panic).
        unsafe {
            match C {
                1 => vst1_u8(p, v[0]),
                2 => vst2_u8(p, uint8x8x2_t(v[0], v[1 % C])),
                3 => vst3_u8(p, uint8x8x3_t(v[0], v[1 % C], v[2 % C])),
                _ => unreachable!("four channels use `horizontal_rgba`"),
            }
        }
    }

    /// The even and the odd pixels among the sixteen that start at `src`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn split<const C: usize>(src: &[u16]) -> [[uint16x8_t; C]; 2] {
        let a = load::<C>(src);
        let b = load::<C>(&src[STEP * C..]);
        [
            std::array::from_fn(|k| vuzp1q_u16(a[k], b[k])),
            std::array::from_fn(|k| vuzp2q_u16(a[k], b[k])),
        ]
    }

    #[target_feature(enable = "neon")]
    pub(super) fn horizontal<const C: usize>(sums: &[u16], out: &mut [u8]) -> usize {
        let pixels = out.len() / C;
        // A step at output `x` reads pixels `2x..2x + 32` of `sums`.
        let readable = (sums.len() / C).saturating_sub(4 * STEP);
        if pixels < STEP || readable == 0 {
            return 0;
        }
        let mut done = 0;
        let [mut even, mut odd] = split::<C>(sums);
        while done + STEP <= pixels && 2 * done <= readable {
            let [next_even, next_odd] = split::<C>(&sums[(2 * done + 2 * STEP) * C..]);
            let bytes: [uint8x8_t; C] = std::array::from_fn(|k| {
                let second = vextq_u16::<1>(even[k], next_even[k]);
                let outer = vaddq_u16(even[k], vextq_u16::<2>(even[k], next_even[k]));
                let inner = vaddq_u16(odd[k], vextq_u16::<1>(odd[k], next_odd[k]));
                let sum = vmlaq_n_u16(outer, inner, 4);
                // `vrshrn` adds 128 before the shift.
                vrshrn_n_u16::<8>(vmlaq_n_u16(sum, second, 6))
            });
            store::<C>(&mut out[done * C..], bytes);
            (even, odd) = (next_even, next_odd);
            done += STEP;
        }
        done
    }

    /// The four-channel pixels `0, 2` and `1, 3` of the four that start at `src`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn split_rgba(src: &[u16]) -> [uint16x8_t; 2] {
        let [a] = load::<1>(src);
        let [b] = load::<1>(&src[8..]);
        let (a, b) = (vreinterpretq_u64_u16(a), vreinterpretq_u64_u16(b));
        [
            vreinterpretq_u16_u64(vzip1q_u64(a, b)),
            vreinterpretq_u16_u64(vzip2q_u64(a, b)),
        ]
    }

    /// [`horizontal`] for four channels, two output pixels per step.
    #[target_feature(enable = "neon")]
    pub(super) fn horizontal_rgba(sums: &[u16], out: &mut [u8]) -> usize {
        // A step at output `x` reads pixels `2x..2x + 8` of `sums`.
        let readable = (sums.len() / 4).saturating_sub(8);
        let (pairs, _) = out.as_chunks_mut::<8>();
        if pairs.is_empty() || sums.len() < 32 {
            return 0;
        }
        let mut done = 0;
        let [mut even, mut odd] = split_rgba(sums);
        for dst in pairs {
            if 2 * done > readable {
                break;
            }
            let [next_even, next_odd] = split_rgba(&sums[(2 * done + 4) * 4..]);
            let second = vextq_u16::<4>(even, next_even);
            let outer = vaddq_u16(even, next_even);
            let inner = vaddq_u16(odd, vextq_u16::<4>(odd, next_odd));
            let sum = vmlaq_n_u16(vmlaq_n_u16(outer, inner, 4), second, 6);
            // SAFETY: `dst` is 8 bytes, which is what the store writes.
            unsafe { vst1_u8(dst.as_mut_ptr(), vrshrn_n_u16::<8>(sum)) };
            (even, odd) = (next_even, next_odd);
            done += 2;
        }
        done
    }
}
