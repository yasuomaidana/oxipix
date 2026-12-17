//! The horizontal, decimating pass of `pyr_down`.
//!
//! The compiler vectorises the scalar loop poorly because it has to separate both the channels and the even
//! from the odd pixels. NEON's structure loads do the former, `uzp` the latter. A four-channel pixel of
//! sums is 64 bits, so there a 64-bit `zip` separates even from odd pixels and keeps the channels together.

use crate::bands::OutBuf;

/// One [`Horizontal`](crate::filter::simd::pyramid) per channel count, so that no kernel branches on
/// the count.
///
/// Output pixel `x` is `[1 4 6 4 1]` over pixels `2x..2x + 5` of `sums` (one lane per channel), plus 128,
/// divided by 256. The weighted sum plus 128 must fit in 16 bits.
#[cfg(test)]
pub(in crate::filter) type Horizontal = for<'a> fn(
    &[u16],
    OutBuf<'a>,
    &dyn for<'b> Fn(&[u16], OutBuf<'b>) -> &'b mut [u8],
) -> &'a mut [u8];

/// One horizontal kernel per channel count, driving the SIMD prefix and delegating the remainder.
macro_rules! kernels {
    ($($name:ident, $c:literal => $neon:ident, $x86:ident),*) => {$(
        pub(in crate::filter) fn $name<'a>(
            sums: &[u16],
            mut out: OutBuf<'a>,
            tail: &dyn for<'b> Fn(&[u16], OutBuf<'b>) -> &'b mut [u8],
        ) -> &'a mut [u8] {
            // No explicit SIMD on other architectures: the scalar code does every pixel.
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let done = {
                let _ = (sums, &mut out);
                0
            };
            // AVX2 is detected at run time; without it the scalar code does every pixel.
            #[cfg(target_arch = "x86_64")]
            let done = super::avx2::$x86(sums, &mut out);
            // SAFETY: NEON is part of the aarch64 baseline of every Rust target with `std`.
            #[cfg(target_arch = "aarch64")]
            let done = unsafe { neon::$neon(sums, &mut out) };
            // SAFETY: the kernel above initialised the first `done` `$c`-channel pixels of `out`.
            unsafe {
                out.assume_prefix_and_fill_tail(done * $c, |rem| tail(&sums[2 * done * $c..], rem))
            }
        }
    )*};
}

kernels!(
    gray, 1 => gray, gray,
    gray_alpha, 2 => gray_alpha, scalar_only,
    rgb, 3 => rgb, scalar_only,
    rgba, 4 => horizontal_rgba, rgba
);

/// Sums five rows into a prefix of `out` (`a + 4 b + 6 c + 4 d + e`) and returns its length; the caller sums
/// the rest.
pub(in crate::filter) fn vertical(rows: [&[u8]; 5], out: &mut [u16]) -> usize {
    #[cfg(target_arch = "x86_64")]
    let done = super::avx2::vertical(rows, out);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the aarch64 baseline of every Rust target with `std`.
    let done = unsafe { neon::vertical(rows, out) };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let done = {
        let _ = (rows, out);
        0
    };
    done
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use crate::bands::OutBuf;
    use core::arch::aarch64::*;

    /// Output pixels per step.
    const STEP: usize = 8;

    /// `out = a + 4 b + 6 c + 4 d + e` over whole steps of 16 bytes, the last one overlapping the one before it when
    /// the length is not a multiple of 16 (it writes the same values again); returns the count, which is the whole
    /// length unless that is under 16.
    #[target_feature(enable = "neon")]
    pub(super) fn vertical(rows: [&[u8]; 5], out: &mut [u16]) -> usize {
        // The rows are as long as `out` or longer: the caller slices them from whole picture rows.
        let len = out.len();
        if len < 16 || rows.iter().any(|r| r.len() < len) {
            return 0;
        }
        let [a, b, c, d, e] = rows.map(|r| &r[..len]);
        let dst = out.as_mut_ptr();
        let step = |i: usize| {
            // SAFETY: `i + 16 <= len`, which every row and `out` hold.
            unsafe {
                let (va, vb, vc, vd, ve) = (
                    vld1q_u8(a.as_ptr().add(i)),
                    vld1q_u8(b.as_ptr().add(i)),
                    vld1q_u8(c.as_ptr().add(i)),
                    vld1q_u8(d.as_ptr().add(i)),
                    vld1q_u8(e.as_ptr().add(i)),
                );
                let six = vdup_n_u8(6);
                let lo = vmlaq_n_u16(
                    vaddl_u8(vget_low_u8(va), vget_low_u8(ve)),
                    vaddl_u8(vget_low_u8(vb), vget_low_u8(vd)),
                    4,
                );
                let hi = vmlaq_n_u16(vaddl_high_u8(va, ve), vaddl_high_u8(vb, vd), 4);
                let lo = vmlal_u8(lo, vget_low_u8(vc), six);
                let hi = vmlal_high_u8(hi, vc, vcombine_u8(six, six));
                vst1q_u16(dst.add(i), lo);
                vst1q_u16(dst.add(i + 8), hi);
            }
        };
        for i in (0..len - 15).step_by(16) {
            step(i);
        }
        if !len.is_multiple_of(16) {
            step(len - 16);
        }
        len
    }

    /// The structure load and store of `C` interleaved channels. A trait, so that every call is static and
    /// the bounds checks can be removed from the loop. NEON is statically enabled on aarch64.
    trait Interleaved<const C: usize> {
        /// Eight pixels of `C` interleaved lanes, one vector per channel.
        fn load(src: &[u16]) -> [uint16x8_t; C];
        /// Stores eight pixels of `C` channels, interleaving them.
        ///
        /// # Safety
        /// `dst` must point to at least `STEP * C` writable bytes.
        unsafe fn store(dst: *mut u8, v: [uint8x8_t; C]);
    }

    /// An [`Interleaved`] type for `$c` channels with the structure load `$ld` and store `$st`.
    macro_rules! channels {
        ($name:ident, $c:literal, |$p:ident| $ld:expr, |$q:ident, $v:ident| $st:expr) => {
            struct $name;

            impl Interleaved<$c> for $name {
                #[inline(always)]
                fn load(src: &[u16]) -> [uint16x8_t; $c] {
                    let $p = src[..STEP * $c].as_ptr();
                    // SAFETY: the slice holds exactly the `8 * $c` elements the load reads; NEON loads have
                    // no alignment requirement beyond that of `u16`.
                    unsafe { $ld }
                }

                #[inline(always)]
                unsafe fn store(dst: *mut u8, $v: [uint8x8_t; $c]) {
                    let $q = dst;
                    // SAFETY: the caller guarantees `dst` has at least `STEP * $c` writable bytes.
                    unsafe { $st }
                }
            }
        };
    }

    channels!(One, 1, |p| [vld1q_u16(p)], |q, v| vst1_u8(q, v[0]));
    channels!(
        Two,
        2,
        |p| {
            let v = vld2q_u16(p);
            [v.0, v.1]
        },
        |q, v| vst2_u8(q, uint8x8x2_t(v[0], v[1]))
    );
    channels!(
        Three,
        3,
        |p| {
            let v = vld3q_u16(p);
            [v.0, v.1, v.2]
        },
        |q, v| vst3_u8(q, uint8x8x3_t(v[0], v[1], v[2]))
    );

    /// The even and the odd pixels among the sixteen that start at `src`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn split<const C: usize, K: Interleaved<C>>(src: &[u16]) -> [[uint16x8_t; C]; 2] {
        let (a, b) = (K::load(src), K::load(&src[STEP * C..]));
        [
            std::array::from_fn(|k| vuzp1q_u16(a[k], b[k])),
            std::array::from_fn(|k| vuzp2q_u16(a[k], b[k])),
        ]
    }

    #[target_feature(enable = "neon")]
    pub(super) fn gray(sums: &[u16], out: &mut OutBuf<'_>) -> usize {
        horizontal::<1, One>(sums, out)
    }

    #[target_feature(enable = "neon")]
    pub(super) fn gray_alpha(sums: &[u16], out: &mut OutBuf<'_>) -> usize {
        horizontal::<2, Two>(sums, out)
    }

    #[target_feature(enable = "neon")]
    pub(super) fn rgb(sums: &[u16], out: &mut OutBuf<'_>) -> usize {
        horizontal::<3, Three>(sums, out)
    }

    // Inlined into each entry point, so that `load` and `store` are direct calls.
    #[inline]
    #[target_feature(enable = "neon")]
    fn horizontal<const C: usize, K: Interleaved<C>>(sums: &[u16], out: &mut OutBuf<'_>) -> usize {
        // A step writes eight output pixels from the next sixteen of `sums` and the sixteen before them.
        // The caller leaves spare room after the row, so there are always sixteen pixels of sums.
        let (first, rest) = sums.split_at(2 * STEP * C);
        let [mut even, mut odd] = split::<C, K>(first);
        let steps = (out.len() / (STEP * C)).min(rest.len() / (2 * STEP * C));
        let dst = out.as_mut_ptr();
        for (s, next) in rest.chunks_exact(2 * STEP * C).take(steps).enumerate() {
            let [next_even, next_odd] = split::<C, K>(next);
            let bytes = combine::<C>(even, odd, next_even, next_odd);
            // SAFETY: `s < steps <= out.len() / (STEP * C)`, so `STEP * C` bytes at `dst.add(s * STEP * C)`
            // are within `out`.
            unsafe { K::store(dst.add(s * STEP * C), bytes) };
            (even, odd) = (next_even, next_odd);
        }
        let pixels = out.len() / C;
        let mut done = steps * STEP;
        // The pixels that do not fill a step: one more step ending at the last pixel, which writes again some
        // of the values of the step before it. The caller leaves room after the sums for its loads.
        if done < pixels && pixels >= STEP {
            let start = pixels - STEP;
            let base = 2 * start * C;
            let [even, odd] = split::<C, K>(&sums[base..]);
            let [next_even, next_odd] = split::<C, K>(&sums[base + 2 * STEP * C..]);
            let bytes = combine::<C>(even, odd, next_even, next_odd);
            // SAFETY: `start + STEP = pixels`, so `STEP * C` bytes at `dst.add(start * C)` are within `out`.
            unsafe { K::store(dst.add(start * C), bytes) };
            done = pixels;
        }
        done
    }

    /// Eight output pixels from the even and odd pixels of two consecutive steps of sums.
    #[inline]
    #[target_feature(enable = "neon")]
    fn combine<const C: usize>(
        even: [uint16x8_t; C],
        odd: [uint16x8_t; C],
        next_even: [uint16x8_t; C],
        next_odd: [uint16x8_t; C],
    ) -> [uint8x8_t; C] {
        std::array::from_fn(|k| {
            let second = vextq_u16::<1>(even[k], next_even[k]);
            let outer = vaddq_u16(even[k], vextq_u16::<2>(even[k], next_even[k]));
            let inner = vaddq_u16(odd[k], vextq_u16::<1>(odd[k], next_odd[k]));
            let sum = vmlaq_n_u16(outer, inner, 4);
            // `vrshrn` adds 128 before the shift.
            vrshrn_n_u16::<8>(vmlaq_n_u16(sum, second, 6))
        })
    }

    /// The four-channel pixels `0, 2` and `1, 3` of the four that start at `src`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn split_rgba(src: &[u16]) -> [uint16x8_t; 2] {
        let [a] = One::load(src);
        let [b] = One::load(&src[8..]);
        let (a, b) = (vreinterpretq_u64_u16(a), vreinterpretq_u64_u16(b));
        [
            vreinterpretq_u16_u64(vzip1q_u64(a, b)),
            vreinterpretq_u16_u64(vzip2q_u64(a, b)),
        ]
    }

    /// [`horizontal`] for four channels, two output pixels per step.
    #[target_feature(enable = "neon")]
    pub(super) fn horizontal_rgba(sums: &[u16], out: &mut OutBuf<'_>) -> usize {
        // A step writes two output pixels from the next four of `sums` and the four before them.
        let (first, rest) = sums.split_at(16);
        let [mut even, mut odd] = split_rgba(first);
        let steps = (out.len() / 8).min(rest.len() / 16);
        let dst = out.as_mut_ptr();
        for (s, next) in rest.as_chunks::<16>().0.iter().take(steps).enumerate() {
            let [next_even, next_odd] = split_rgba(next);
            let second = vextq_u16::<4>(even, next_even);
            let outer = vaddq_u16(even, next_even);
            let inner = vaddq_u16(odd, vextq_u16::<4>(odd, next_odd));
            let sum = vmlaq_n_u16(vmlaq_n_u16(outer, inner, 4), second, 6);
            // SAFETY: `s < steps <= out.len() / 8`, so 8 bytes at `dst.add(s * 8)` are within `out`.
            unsafe { vst1_u8(dst.add(s * 8), vrshrn_n_u16::<8>(sum)) };
            (even, odd) = (next_even, next_odd);
        }
        let pixels = out.len() / 4;
        let mut done = steps * 2;
        // The last pixel of an odd count: a step ending there rewrites the one before it.
        if done < pixels && pixels >= 2 {
            let start = pixels - 2;
            let base = 8 * start;
            let [even, odd] = split_rgba(&sums[base..]);
            let [next_even, next_odd] = split_rgba(&sums[base + 16..]);
            let second = vextq_u16::<4>(even, next_even);
            let outer = vaddq_u16(even, next_even);
            let inner = vaddq_u16(odd, vextq_u16::<4>(odd, next_odd));
            let sum = vmlaq_n_u16(vmlaq_n_u16(outer, inner, 4), second, 6);
            // SAFETY: `start + 2 = pixels`, so 8 bytes at `dst.add(4 * start)` are within `out`.
            unsafe { vst1_u8(dst.add(4 * start), vrshrn_n_u16::<8>(sum)) };
            done = pixels;
        }
        done
    }
}
