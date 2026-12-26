//! The 32-byte lanes of the median kernels: `wide`'s, and on x86_64 the AVX2 register behind run-time detection.
//! `wide` picks its instructions when it is compiled, so a build for the baseline x86_64 runs its lanes as two
//! SSE2 halves.

use super::Lane;

/// What a median network needs from its lanes.
pub(in crate::filter) trait Lanes: Copy {
    fn from_bytes(bytes: [u8; 32]) -> Self;
    fn to_bytes(self) -> [u8; 32];
    /// The smaller byte of each pair.
    fn lower(self, other: Self) -> Self;
    /// The larger byte of each pair.
    fn upper(self, other: Self) -> Self;
}

impl Lanes for Lane {
    #[inline(always)]
    fn from_bytes(bytes: [u8; 32]) -> Self {
        Lane::from(bytes)
    }

    #[inline(always)]
    fn to_bytes(self) -> [u8; 32] {
        self.to_array()
    }

    #[inline(always)]
    fn lower(self, other: Self) -> Self {
        self.min(other)
    }

    #[inline(always)]
    fn upper(self, other: Self) -> Self {
        self.max(other)
    }
}

/// Whether a kernel takes its AVX2 entry: where `allowed`, on a CPU that has AVX2.
#[cfg(target_arch = "x86_64")]
pub(in crate::filter) fn use_avx2(allowed: bool) -> bool {
    allowed && std::arch::is_x86_feature_detected!("avx2")
}

#[cfg(target_arch = "x86_64")]
pub(in crate::filter) use avx2::Avx2;

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::Lanes;
    use std::arch::x86_64::{
        __m256i, _mm256_loadu_si256, _mm256_max_epu8, _mm256_min_epu8, _mm256_storeu_si256,
    };

    /// 32 bytes in an AVX2 register.
    ///
    /// Its operations compile to AVX2 instructions only inside a function with the `avx2` target feature, and
    /// executing them on a CPU without AVX2 is undefined behaviour. Only the kernels' AVX2 entries, which run
    /// after the CPU was checked, name this type.
    #[derive(Clone, Copy)]
    pub(in crate::filter) struct Avx2(__m256i);

    impl Lanes for Avx2 {
        #[inline(always)]
        fn from_bytes(bytes: [u8; 32]) -> Self {
            // SAFETY: `bytes` is 32 readable bytes and the load is unaligned; AVX2 as the type requires.
            Self(unsafe { _mm256_loadu_si256(bytes.as_ptr().cast()) })
        }

        #[inline(always)]
        fn to_bytes(self) -> [u8; 32] {
            let mut bytes = [0; 32];
            // SAFETY: `bytes` is 32 writable bytes and the store is unaligned; AVX2 as the type requires.
            unsafe { _mm256_storeu_si256(bytes.as_mut_ptr().cast(), self.0) };
            bytes
        }

        #[inline(always)]
        fn lower(self, other: Self) -> Self {
            // SAFETY: AVX2 is present, see the type.
            Self(unsafe { _mm256_min_epu8(self.0, other.0) })
        }

        #[inline(always)]
        fn upper(self, other: Self) -> Self {
            // SAFETY: AVX2 is present, see the type.
            Self(unsafe { _mm256_max_epu8(self.0, other.0) })
        }
    }
}
