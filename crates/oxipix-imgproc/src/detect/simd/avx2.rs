//! 32-byte lanes for x86_64 CPUs with AVX2, behind run-time detection.

use super::super::fast::Scan;
use super::super::features::Corner;
use super::super::lanes::Lanes;
use std::arch::x86_64::{
    __m256i, _mm256_adds_epu8, _mm256_and_si256, _mm256_andnot_si256, _mm256_cmpeq_epi8,
    _mm256_loadu_si256, _mm256_max_epu8, _mm256_min_epu8, _mm256_or_si256, _mm256_set1_epi8,
    _mm256_storeu_si256, _mm256_subs_epu8, _mm256_testz_si256,
};
use std::ops::Range;

/// Bytes per vector.
pub(super) const LANES: usize = 32;

/// 32 bytes in an AVX2 register.
///
/// Its operations compile to AVX2 instructions only inside a function with the `avx2` target feature, and
/// executing them on a CPU without AVX2 is undefined behaviour. The type is private to this module and is
/// only ever used by [`rows`], which checks the CPU first.
#[derive(Clone, Copy)]
pub(super) struct Avx2(__m256i);

macro_rules! lane_op {
    ($name:ident, $intrinsic:ident) => {
        #[inline(always)]
        fn $name(self, other: Self) -> Self {
            // SAFETY: an `Avx2` only exists inside `rows`, which has checked for AVX2.
            Self(unsafe { $intrinsic(self.0, other.0) })
        }
    };
}

impl Lanes for Avx2 {
    const N: usize = LANES;

    #[inline(always)]
    fn load(src: &[u8]) -> Self {
        let src: &[u8; LANES] = src[..LANES].try_into().unwrap();
        // SAFETY: `src` is 32 readable bytes and the load is unaligned; AVX2 as for every operation here.
        Self(unsafe { _mm256_loadu_si256(src.as_ptr().cast()) })
    }

    #[inline(always)]
    fn store(self, dst: &mut [u8]) {
        let dst: &mut [u8; LANES] = (&mut dst[..LANES]).try_into().unwrap();
        // SAFETY: `dst` is 32 writable bytes and the store is unaligned.
        unsafe { _mm256_storeu_si256(dst.as_mut_ptr().cast(), self.0) }
    }

    #[inline(always)]
    fn splat(value: u8) -> Self {
        // SAFETY: AVX2 is present, see the type.
        Self(unsafe { _mm256_set1_epi8(value as i8) })
    }

    lane_op!(min, _mm256_min_epu8);
    lane_op!(max, _mm256_max_epu8);
    lane_op!(add_sat, _mm256_adds_epu8);
    lane_op!(sub_sat, _mm256_subs_epu8);
    lane_op!(and, _mm256_and_si256);
    lane_op!(or, _mm256_or_si256);

    #[inline(always)]
    fn gt(self, other: Self) -> Self {
        // `self > other` unless the saturating difference is zero.
        // SAFETY: AVX2 is present, see the type.
        Self(unsafe {
            let equal_to_zero =
                _mm256_cmpeq_epi8(_mm256_subs_epu8(self.0, other.0), _mm256_set1_epi8(0));
            _mm256_andnot_si256(equal_to_zero, _mm256_set1_epi8(-1))
        })
    }

    #[inline(always)]
    fn any(self) -> bool {
        // SAFETY: AVX2 is present, see the type.
        unsafe { _mm256_testz_si256(self.0, self.0) == 0 }
    }
}

/// [`Scan::rows`] with AVX2 lanes.
#[target_feature(enable = "avx2")]
fn rows_avx2(scan: &Scan<'_>, rows: Range<usize>, suppress: bool) -> Vec<Corner> {
    scan.rows::<Avx2>(rows, suppress)
}

/// The corners of `rows`; panics when the CPU has no AVX2.
pub(super) fn rows(scan: &Scan<'_>, rows: Range<usize>, suppress: bool) -> Vec<Corner> {
    assert!(std::arch::is_x86_feature_detected!("avx2"));
    // SAFETY: AVX2 was just detected.
    unsafe { rows_avx2(scan, rows, suppress) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;

    /// Every operation, lane by lane, against the scalar lanes.
    fn check_lanes() {
        let (a, b) = (noise(32, 1, 1).into_raw(), noise(32, 1, 2).into_raw());
        let scalar = |f: fn([u8; 32], [u8; 32]) -> [u8; 32]| {
            f(a.clone().try_into().unwrap(), b.clone().try_into().unwrap())
        };
        let both = |f: fn(Avx2, Avx2) -> Avx2| {
            let mut out = [0; 32];
            f(Avx2::load(&a), Avx2::load(&b)).store(&mut out);
            out
        };
        assert_eq!(both(Lanes::min), scalar(Lanes::min));
        assert_eq!(both(Lanes::max), scalar(Lanes::max));
        assert_eq!(both(Lanes::add_sat), scalar(Lanes::add_sat));
        assert_eq!(both(Lanes::sub_sat), scalar(Lanes::sub_sat));
        assert_eq!(both(Lanes::gt), scalar(Lanes::gt));
        assert_eq!(both(Lanes::and), scalar(Lanes::and));
        assert_eq!(both(Lanes::or), scalar(Lanes::or));
        assert!(Avx2::splat(1).any() && !Avx2::splat(0).any());
    }

    #[test]
    fn lanes_equal_the_scalar_ones() {
        let _ = std::arch::is_x86_feature_detected!("avx2").then(check_lanes);
    }

    /// The AVX2 kernel lists the corners the scalar kernel lists, for many sizes, thresholds and contents.
    fn check_rows() {
        for (w, h, seed) in [
            (38, 9, 1),
            (39, 12, 2),
            (64, 20, 3),
            (70, 33, 4),
            (200, 40, 5),
        ] {
            for threshold in [0, 3, 20, 100, 254] {
                let mut image = noise(w, h, seed);
                if seed % 2 == 0 {
                    image.iter_mut().for_each(|v| *v = 100 + *v % 7);
                }
                let scan = Scan::new(image.as_raw(), (w as usize, h as usize), threshold);
                for suppress in [false, true] {
                    let band = 3..h as usize - 3;
                    assert_eq!(
                        rows(&scan, band.clone(), suppress),
                        scan.rows::<[u8; 1]>(band, suppress)
                    );
                }
            }
        }
    }

    #[test]
    fn rows_equal_the_scalar_kernel() {
        let _ = std::arch::is_x86_feature_detected!("avx2").then(check_rows);
    }
}
