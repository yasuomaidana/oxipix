//! The passes of `pyr_up` for x86-64 with AVX2, chosen at run time.
//!
//! The compiler vectorises the vertical pass with the baseline SSE2 but not the horizontal one, which has to
//! interleave the even and the odd output pixels. Here every step filters sixteen lanes of the padded sums
//! into sixteen even and sixteen odd output lanes (all unaligned loads at the offsets of one, two and three
//! pixels, so without any shuffle) and interleaves them pixel by pixel with `unpack` or, for three channels,
//! with `pshufb`. Each kernel does a prefix of the work and returns how much; the scalar code does the rest,
//! and on other CPUs and architectures all of it.

/// `upper = a + 6 b + c` and `lower = 4 (b + c)` for a prefix of the elements, and the length of the prefix.
pub(in crate::filter) fn vertical(rows: [&[u8]; 3], upper: &mut [u16], lower: &mut [u16]) -> usize {
    #[cfg(not(target_arch = "x86_64"))]
    let done = {
        let _ = (rows, upper, lower);
        0
    };
    #[cfg(target_arch = "x86_64")]
    // SAFETY: the closure only runs when AVX2 is available.
    let done = avx2_or_zero(|| unsafe { avx2::vertical(rows, upper, lower) });
    done
}

/// Whether AVX2 is available, else zero.
#[cfg(target_arch = "x86_64")]
fn avx2_or_zero(kernel: impl FnOnce() -> usize) -> usize {
    std::is_x86_feature_detected!("avx2")
        .then(kernel)
        .unwrap_or(0)
}

/// The kernels for one, two, three and four channels, so that none branches on the count.
///
/// Each writes a prefix of the output lanes of one row and returns how many; the caller computes the others.
///
/// Output lane `i` of the even pixels is `(p + 6 q + r + 32) / 64` and of the odd ones `(q + r + 8) / 16`,
/// where `p`, `q` and `r` are lanes `i`, `i + C` and `i + 2 C` of `sums` (`C` lanes per pixel). The sums must
/// be at most 16320 so that nothing overflows 16 bits. `out` takes two pixels per pixel of `sums`.
macro_rules! kernels {
    ($($name:ident => $avx2:ident),*) => {$(
        pub(in crate::filter) fn $name(sums: &[u16], out: &mut [u8]) -> usize {
            #[cfg(not(target_arch = "x86_64"))]
            let done = {
                let _ = (sums, out);
                0
            };
            #[cfg(target_arch = "x86_64")]
            // SAFETY: the closure only runs when AVX2 is available.
            let done = avx2_or_zero(|| unsafe { avx2::$avx2(sums, out) });
            done
        }
    )*};
}

kernels!(gray => gray, gray_alpha => gray_alpha, rgb => rgb, rgba => rgba);

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use core::arch::x86_64::*;

    /// Lanes of the sums that a step reads.
    const READ: usize = 16;

    /// `upper = a + 6 b + c` and `lower = 4 (b + c)` for sixteen elements per step.
    #[target_feature(enable = "avx2")]
    pub(super) fn vertical([a, b, c]: [&[u8]; 3], upper: &mut [u16], lower: &mut [u16]) -> usize {
        let n = upper.len();
        let (a, b, c, lower) = (&a[..n], &b[..n], &c[..n], &mut lower[..n]);
        let widen = |chunk: &[u8; READ]| {
            // SAFETY: the chunk is the sixteen bytes that the load reads.
            unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(chunk.as_ptr().cast())) }
        };
        let six = _mm256_set1_epi16(6);
        let rows = a.as_chunks::<READ>().0.iter().zip(b.as_chunks::<READ>().0);
        let sums = upper
            .as_chunks_mut::<READ>()
            .0
            .iter_mut()
            .zip(lower.as_chunks_mut::<READ>().0);
        let mut done = 0;
        for (((a, b), c), (up, low)) in rows.zip(c.as_chunks::<READ>().0).zip(sums) {
            let (a, b, c) = (widen(a), widen(b), widen(c));
            let upper = _mm256_add_epi16(_mm256_add_epi16(a, c), _mm256_mullo_epi16(b, six));
            let lower = _mm256_slli_epi16::<2>(_mm256_add_epi16(b, c));
            // SAFETY: each destination chunk is the sixteen `u16`s that the store writes.
            unsafe {
                _mm256_storeu_si256(up.as_mut_ptr().cast(), upper);
                _mm256_storeu_si256(low.as_mut_ptr().cast(), lower);
            }
            done += READ;
        }
        done
    }

    /// Interleaves sixteen even and sixteen odd output lanes of `C` lanes per pixel pixel by pixel.
    trait Interleave {
        /// Lanes per pixel.
        const C: usize;
        /// Lanes that a store consumes.
        const USED: usize;
        /// Writes `2 * USED` bytes at `dst`.
        ///
        /// # Safety
        ///
        /// AVX2 must be available and `dst` valid for `2 * USED` bytes.
        unsafe fn store(even: __m128i, odd: __m128i, dst: *mut u8);
    }

    /// Stores two 16-byte vectors at `dst` and `dst + 16`.
    ///
    /// # Safety
    ///
    /// `dst` must be valid for 32 bytes.
    #[inline(always)]
    unsafe fn store_pair(lo: __m128i, hi: __m128i, dst: *mut u8) {
        // SAFETY: by the caller's guarantee, unaligned stores.
        unsafe {
            _mm_storeu_si128(dst.cast(), lo);
            _mm_storeu_si128(dst.add(16).cast(), hi);
        }
    }

    /// An [`Interleave`] type that unpacks units of `$c` bytes with `$lo` and `$hi`.
    macro_rules! unpacked {
        ($name:ident, $c:literal, $lo:ident, $hi:ident) => {
            struct $name;

            impl Interleave for $name {
                const C: usize = $c;
                const USED: usize = 16;

                #[inline(always)]
                unsafe fn store(even: __m128i, odd: __m128i, dst: *mut u8) {
                    // SAFETY: by the caller's guarantee.
                    unsafe { store_pair($lo(even, odd), $hi(even, odd), dst) }
                }
            }
        };
    }

    unpacked!(One, 1, _mm_unpacklo_epi8, _mm_unpackhi_epi8);
    unpacked!(Two, 2, _mm_unpacklo_epi16, _mm_unpackhi_epi16);
    unpacked!(Four, 4, _mm_unpacklo_epi32, _mm_unpackhi_epi32);

    /// `pshufb` mask for the 16 output bytes from `base` on of 5 three-byte pixels pairs, taking the bytes of
    /// even (or odd) pixels and zeroing the others.
    const fn mask(base: usize, even: bool) -> [u8; 16] {
        let mut m = [0x80; 16];
        let mut u = 0;
        while u < 16 {
            // Output pixel `g` of three bytes; even ones come from the even vector.
            let t = base + u;
            let (g, k) = (t / 3, t % 3);
            if (g % 2 == 0) == even {
                m[u] = ((g / 2) * 3 + k) as u8;
            }
            u += 1;
        }
        m
    }

    /// The masks of the two stores, at output bytes 0 and 14, of the even and of the odd lanes.
    const EVEN: [[u8; 16]; 2] = [mask(0, true), mask(14, true)];
    const ODD: [[u8; 16]; 2] = [mask(0, false), mask(14, false)];

    struct Three;

    impl Interleave for Three {
        const C: usize = 3;
        // Five pixels; the sixteenth lane is read but not used.
        const USED: usize = 15;

        #[inline(always)]
        unsafe fn store(even: __m128i, odd: __m128i, dst: *mut u8) {
            for (k, offset) in [0, 14].into_iter().enumerate() {
                // SAFETY: the masks are 16 bytes; the store ends at byte 30 of the 30 that are valid.
                unsafe {
                    let from_even = _mm_loadu_si128(EVEN[k].as_ptr().cast());
                    let from_odd = _mm_loadu_si128(ODD[k].as_ptr().cast());
                    let both = _mm_or_si128(
                        _mm_shuffle_epi8(even, from_even),
                        _mm_shuffle_epi8(odd, from_odd),
                    );
                    _mm_storeu_si128(dst.add(offset).cast(), both);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn gray(sums: &[u16], out: &mut [u8]) -> usize {
        horizontal::<One>(sums, out)
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn gray_alpha(sums: &[u16], out: &mut [u8]) -> usize {
        horizontal::<Two>(sums, out)
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn rgb(sums: &[u16], out: &mut [u8]) -> usize {
        horizontal::<Three>(sums, out)
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn rgba(sums: &[u16], out: &mut [u8]) -> usize {
        horizontal::<Four>(sums, out)
    }

    /// Eight bit lanes of the sixteen `u16` lanes of `v`, which are at most 255.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn narrow(v: __m256i) -> __m128i {
        _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v))
    }

    // Inlined into each entry point, so that `store` is a direct call.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn horizontal<K: Interleave>(sums: &[u16], out: &mut [u8]) -> usize {
        let n = out.len() / 2;
        // The loads reach two pixels past the lanes of the last step.
        assert!(
            sums.len() >= n + 2 * K::C,
            "sums hold two pixels more than the output lanes"
        );
        // A step needs sixteen lanes, of which it uses `K::USED`.
        let steps = if n < READ {
            0
        } else {
            (n - READ) / K::USED + 1
        };
        let (six, c32, c8) = (
            _mm256_set1_epi16(6),
            _mm256_set1_epi16(32),
            _mm256_set1_epi16(8),
        );
        let load = |i: usize| {
            // SAFETY: `i + READ <= sums.len()` for every call below, see the loop.
            unsafe { _mm256_loadu_si256(sums.as_ptr().add(i).cast()) }
        };
        for step in 0..steps {
            let i = step * K::USED;
            // `i + READ <= n`, so the loads end at `n + 2 C <= sums.len()`.
            let (p, q, r) = (load(i), load(i + K::C), load(i + 2 * K::C));
            let even = _mm256_srli_epi16::<6>(_mm256_add_epi16(
                _mm256_add_epi16(p, r),
                _mm256_add_epi16(_mm256_mullo_epi16(q, six), c32),
            ));
            let odd = _mm256_srli_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(q, r), c8));
            // SAFETY: AVX2 is enabled; the store writes below `2 (i + READ) <= 2 n = out.len()`.
            unsafe { K::store(narrow(even), narrow(odd), out.as_mut_ptr().add(2 * i)) };
        }
        steps * K::USED
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn shuffle_masks_match_compiled_tables_and_interleave_three_channels() {
            let cases = [
                (0usize, true, EVEN[0]),
                (14, true, EVEN[1]),
                (0, false, ODD[0]),
                (14, false, ODD[1]),
            ];
            for (base, even, want) in cases {
                let got = mask(std::hint::black_box(base), std::hint::black_box(even));
                assert_eq!(got, want, "base={base} even={even}");
                for (u, &lane) in got.iter().enumerate() {
                    let pixel = (base + u) / 3;
                    assert_eq!(lane != 0x80, (pixel % 2 == 0) == even);
                }
            }
        }
    }
}
