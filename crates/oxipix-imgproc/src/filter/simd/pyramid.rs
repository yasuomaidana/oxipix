//! The horizontal, decimating pass of `pyr_down`.
//!
//! The compiler vectorises the scalar loop poorly because it has to separate both the channels and the even
//! from the odd pixels. NEON's structure loads do the former, `uzp` the latter. A four-channel pixel of
//! sums is 64 bits, so there a 64-bit `zip` separates even from odd pixels and keeps the channels together.

/// A vector of `len` bytes that `fill` writes completely, without zeroing the allocation first.
///
/// The filter writes each byte of its output exactly once and never reads it, so the zero fill of a new
/// picture would be a whole extra pass over memory (a tenth of the time of the fast kernels).
pub(in crate::filter) fn filled(len: usize, fill: impl FnOnce(&mut [u8])) -> Vec<u8> {
    let mut data = Vec::<u8>::with_capacity(len);
    let spare = &mut data.spare_capacity_mut()[..len];
    // SAFETY: `MaybeUninit<u8>` has the layout of `u8`; `fill` only stores to the slice (the filter never
    // reads its output) and writes all `len` bytes before `set_len` below makes them visible.
    fill(unsafe { &mut *(std::ptr::from_mut(spare) as *mut [u8]) });
    // SAFETY: `fill` returned, so all `len` bytes are initialised (a panic in `fill` unwinds past this line
    // and drops the empty vector).
    unsafe { data.set_len(len) };
    data
}

/// Writes a prefix of the output pixels of one row and returns how many; the caller computes the others.
///
/// Output pixel `x` is `[1 4 6 4 1]` over pixels `2x..2x + 5` of `sums` (one lane per channel), plus 128,
/// divided by 256. The weighted sum plus 128 must fit in 16 bits.
#[cfg(test)]
pub(in crate::filter) type Horizontal = fn(&[u16], &mut [u8]) -> usize;

/// One [`Horizontal`] per channel count, so that no kernel branches on the count.
macro_rules! kernels {
    ($($name:ident => $neon:ident, $x86:ident),*) => {$(
        pub(in crate::filter) fn $name(sums: &[u16], out: &mut [u8]) -> usize {
            // No explicit SIMD on other architectures: the scalar code does every pixel.
            #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
            let done = {
                let _ = (sums, out);
                0
            };
            // AVX2 is detected at run time; without it the scalar code does every pixel.
            #[cfg(target_arch = "x86_64")]
            let done = super::avx2::$x86(sums, out);
            // SAFETY: NEON is part of the aarch64 baseline of every Rust target with `std`.
            #[cfg(target_arch = "aarch64")]
            let done = unsafe { neon::$neon(sums, out) };
            done
        }
    )*};
}

kernels!(
    gray => gray, gray,
    gray_alpha => gray_alpha, scalar_only,
    rgb => rgb, scalar_only,
    rgba => horizontal_rgba, rgba
);

/// Sums five rows into a prefix of `out` (`a + 4 b + 6 c + 4 d + e`) and returns its length; the caller sums
/// the rest.
pub(in crate::filter) fn vertical(rows: [&[u8]; 5], out: &mut [u16]) -> usize {
    #[cfg(target_arch = "x86_64")]
    let done = super::avx2::vertical(rows, out);
    // The compiler vectorises the scalar loop well enough with NEON, which every aarch64 target has.
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = (rows, out);
        0
    };
    done
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// Output pixels per step.
    const STEP: usize = 8;

    /// The structure load and store of `C` interleaved channels. A trait, so that every call is static and
    /// the bounds checks can be removed from the loop. NEON is statically enabled on aarch64.
    trait Interleaved<const C: usize> {
        /// Eight pixels of `C` interleaved lanes, one vector per channel.
        fn load(src: &[u16]) -> [uint16x8_t; C];
        /// Stores eight pixels of `C` channels, interleaving them.
        fn store(dst: &mut [u8], v: [uint8x8_t; C]);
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
                fn store(dst: &mut [u8], $v: [uint8x8_t; $c]) {
                    let $q = dst[..STEP * $c].as_mut_ptr();
                    // SAFETY: the slice holds exactly the `8 * $c` bytes the store writes.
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
    pub(super) fn gray(sums: &[u16], out: &mut [u8]) -> usize {
        horizontal::<1, One>(sums, out)
    }

    #[target_feature(enable = "neon")]
    pub(super) fn gray_alpha(sums: &[u16], out: &mut [u8]) -> usize {
        horizontal::<2, Two>(sums, out)
    }

    #[target_feature(enable = "neon")]
    pub(super) fn rgb(sums: &[u16], out: &mut [u8]) -> usize {
        horizontal::<3, Three>(sums, out)
    }

    // Inlined into each entry point, so that `load` and `store` are direct calls.
    #[inline]
    #[target_feature(enable = "neon")]
    fn horizontal<const C: usize, K: Interleaved<C>>(sums: &[u16], out: &mut [u8]) -> usize {
        // A step writes eight output pixels from the next sixteen of `sums` and the sixteen before them. The
        // chunks bound the steps, so the loop has no bounds checks.
        // The caller leaves spare room after the row, so there are always sixteen pixels of sums.
        let (first, rest) = sums.split_at(2 * STEP * C);
        let [mut even, mut odd] = split::<C, K>(first);
        let mut done = 0;
        for (dst, next) in out
            .chunks_exact_mut(STEP * C)
            .zip(rest.chunks_exact(2 * STEP * C))
        {
            let [next_even, next_odd] = split::<C, K>(next);
            let bytes: [uint8x8_t; C] = std::array::from_fn(|k| {
                let second = vextq_u16::<1>(even[k], next_even[k]);
                let outer = vaddq_u16(even[k], vextq_u16::<2>(even[k], next_even[k]));
                let inner = vaddq_u16(odd[k], vextq_u16::<1>(odd[k], next_odd[k]));
                let sum = vmlaq_n_u16(outer, inner, 4);
                // `vrshrn` adds 128 before the shift.
                vrshrn_n_u16::<8>(vmlaq_n_u16(sum, second, 6))
            });
            K::store(dst, bytes);
            (even, odd) = (next_even, next_odd);
            done += STEP;
        }
        done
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
    pub(super) fn horizontal_rgba(sums: &[u16], out: &mut [u8]) -> usize {
        // A step writes two output pixels from the next four of `sums` and the four before them.
        let (first, rest) = sums.split_at(16);
        let [mut even, mut odd] = split_rgba(first);
        let mut done = 0;
        for (dst, next) in out
            .as_chunks_mut::<8>()
            .0
            .iter_mut()
            .zip(rest.as_chunks::<16>().0)
        {
            let [next_even, next_odd] = split_rgba(next);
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
