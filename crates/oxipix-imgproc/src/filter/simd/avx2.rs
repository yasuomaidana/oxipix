//! AVX2 kernels of `pyr_down`, chosen at run time on x86-64 (the baseline target only has SSE2).
//!
//! The vertical pass widens bytes to 16 bits and sums five rows sixteen lanes at a time. The horizontal pass
//! has a kernel for one and for four channels (the two with no spare time against OpenCV); the other channel
//! counts, and CPUs without AVX2, leave all the work to the scalar code.
//!
//! The sums are at most 255 * 16 = 4080, so they also fit the signed 16-bit lanes of `madd`.

use core::arch::x86_64::*;
use std::mem::MaybeUninit;

/// Runs `kernel` when the CPU has AVX2, otherwise claims no work done.
#[inline]
fn detected(kernel: impl FnOnce() -> usize) -> usize {
    is_x86_feature_detected!("avx2")
        .then(kernel)
        .unwrap_or_default()
}

/// The channel counts without an AVX2 kernel: the scalar code does it all.
pub(super) fn scalar_only(_: &[u16], _: &mut [MaybeUninit<u8>]) -> usize {
    0
}

/// Sums five rows into `out` for a prefix of `out.len() / 16 * 16` lanes and returns its length.
pub(super) fn vertical(rows: [&[u8]; 5], out: &mut [u16]) -> usize {
    // SAFETY: AVX2 was detected; the kernel only touches the first `out.len() / 16 * 16` lanes of each slice.
    detected(|| unsafe { vertical_avx2(rows, out) })
}

#[target_feature(enable = "avx2")]
fn vertical_avx2(rows: [&[u8]; 5], out: &mut [u16]) -> usize {
    const LANES: usize = 16;
    let [a, b, c, d, e] = rows.map(|row| row.as_chunks::<LANES>().0);
    let (dst, _) = out.as_chunks_mut::<LANES>();
    let n = dst
        .len()
        .min(a.len())
        .min(b.len())
        .min(c.len())
        .min(d.len())
        .min(e.len());
    let wide = |src: &[u8; LANES]| {
        // SAFETY: the array holds the 16 bytes read; the load has no alignment requirement.
        unsafe { _mm256_cvtepu8_epi16(_mm_loadu_si128(src.as_ptr().cast())) }
    };
    for (i, dst) in dst[..n].iter_mut().enumerate() {
        let (outer, mid, centre) = (
            _mm256_add_epi16(wide(&a[i]), wide(&e[i])),
            _mm256_add_epi16(wide(&b[i]), wide(&d[i])),
            wide(&c[i]),
        );
        // a + e + 4 (b + d + c) + 2 c
        let inner = _mm256_slli_epi16::<2>(_mm256_add_epi16(mid, centre));
        let sum = _mm256_add_epi16(
            _mm256_add_epi16(outer, inner),
            _mm256_add_epi16(centre, centre),
        );
        // SAFETY: `dst` is 16 lanes of 16 bits, 32 bytes, which is what the store writes.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), sum) };
    }
    n * LANES
}

/// One channel: sixteen output pixels per step. See [`super::Horizontal`](super).
pub(super) fn gray(sums: &[u16], out: &mut [MaybeUninit<u8>]) -> usize {
    // SAFETY: AVX2 was detected; the kernel checks the lengths of both slices.
    detected(|| unsafe { gray_avx2(sums, out) })
}

/// Eight output pixels from `sums[2 * first..]`, as 32-bit lanes (before rounding).
///
/// Pixels `2x, 2x + 1` are one 32-bit lane, so `madd` with `[1 4]` and `[6 4]` does four of the five taps
/// (on the lanes at `x` and `x + 1`), and the fifth is the low half of the lane at `x + 2`.
#[inline]
#[target_feature(enable = "avx2")]
fn gray_eight(sums: &[u16; 20]) -> __m256i {
    // SAFETY: the loads read 16 lanes at offsets 0, 2 and 4 of an array of 20, within bounds.
    let (first, second, third) = unsafe {
        let p = sums.as_ptr();
        (
            _mm256_loadu_si256(p.cast()),
            _mm256_loadu_si256(p.add(2).cast()),
            _mm256_loadu_si256(p.add(4).cast()),
        )
    };
    let outer = _mm256_madd_epi16(first, _mm256_set1_epi32((4 << 16) | 1));
    let inner = _mm256_madd_epi16(second, _mm256_set1_epi32((4 << 16) | 6));
    let last = _mm256_and_si256(third, _mm256_set1_epi32(0xffff));
    let sum = _mm256_add_epi32(_mm256_add_epi32(outer, inner), last);
    _mm256_srli_epi32::<8>(_mm256_add_epi32(sum, _mm256_set1_epi32(128)))
}

#[target_feature(enable = "avx2")]
fn gray_avx2(sums: &[u16], out: &mut [MaybeUninit<u8>]) -> usize {
    // A step of 16 outputs reads 36 lanes of sums, 32 on from the previous step.
    let steps = sums.len().saturating_sub(4) / 32;
    let mut done = 0;
    for (dst, at) in out
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .zip((0..steps).map(|s| s * 32))
    {
        let low = gray_eight(sums[at..][..20].try_into().expect("20 lanes"));
        let high = gray_eight(sums[at + 16..][..20].try_into().expect("20 lanes"));
        // 8 + 8 values of at most 255 in 32 bits, to 16 bytes in order.
        let words = _mm256_packus_epi32(low, high);
        let bytes = _mm256_packus_epi16(words, words);
        let ordered = _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 0, 0, 0, 0));
        // SAFETY: `dst` is 16 bytes, which is what the store of the low half writes.
        unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm256_castsi256_si128(ordered)) };
        done += 16;
    }
    done
}

/// Four channels: eight output pixels per step.
pub(super) fn rgba(sums: &[u16], out: &mut [MaybeUninit<u8>]) -> usize {
    // SAFETY: AVX2 was detected; the kernel checks the lengths of both slices.
    detected(|| unsafe { rgba_avx2(sums, out) })
}

/// The rounded 5 x 1 sums of four pixels (16 lanes) at `src`, with the pixels `0..4` of `src` as the first.
///
/// Every pixel is computed, though only every second one is an output; the loads are cheap and the pixels
/// need no deinterleaving before the sums.
#[inline]
#[target_feature(enable = "avx2")]
fn rgba_four(src: &[u16; 32]) -> __m256i {
    // SAFETY: the loads read 16 lanes at offsets 0, 4, 8, 12 and 16 of an array of 32, within bounds.
    let [l0, l1, l2, l3, l4] = unsafe {
        let p = src.as_ptr();
        [0, 4, 8, 12, 16].map(|k| _mm256_loadu_si256(p.add(k).cast()))
    };
    let outer = _mm256_add_epi16(l0, l4);
    let inner = _mm256_slli_epi16::<2>(_mm256_add_epi16(l1, l3));
    let centre = _mm256_mullo_epi16(l2, _mm256_set1_epi16(6));
    let sum = _mm256_add_epi16(_mm256_add_epi16(outer, inner), centre);
    _mm256_srli_epi16::<8>(_mm256_add_epi16(sum, _mm256_set1_epi16(128)))
}

#[target_feature(enable = "avx2")]
fn rgba_avx2(sums: &[u16], out: &mut [MaybeUninit<u8>]) -> usize {
    // A step of 8 outputs, 16 pixels of 4 lanes, reads 80 lanes of sums, 64 on from the previous step.
    let steps = sums.len().saturating_sub(16) / 64;
    let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let mut done = 0;
    for (dst, at) in out
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip((0..steps).map(|s| s * 64))
    {
        let four = |k: usize| rgba_four(sums[at + 16 * k..][..32].try_into().expect("32 lanes"));
        // Bytes of the pixels 0 1 4 5 | 2 3 6 7 and 8 9 12 13 | 10 11 14 15.
        let a = _mm256_packus_epi16(four(0), four(1));
        let b = _mm256_packus_epi16(four(2), four(3));
        // The even pixels: 0 4 8 12 | 2 6 10 14, then in order.
        let even =
            _mm256_shuffle_ps::<0b10_00_10_00>(_mm256_castsi256_ps(a), _mm256_castsi256_ps(b));
        let ordered = _mm256_permutevar8x32_epi32(_mm256_castps_si256(even), order);
        // SAFETY: `dst` is 32 bytes, which is what the store writes.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), ordered) };
        done += 8;
    }
    done
}
