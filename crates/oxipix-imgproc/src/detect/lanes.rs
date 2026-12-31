//! The byte-lane operations the FAST kernel is written in.
//!
//! The kernel is generic over [`Lanes`]. [`wide::u8x16`] is the vector path (NEON, SSE2 or SIMD128 behind a safe
//! API) and `[u8; 1]` the scalar one, used for narrow pictures and as the reference of the vector path.

use wide::u8x16;

/// The vector the kernel uses.
pub(crate) type Wide = u8x16;

/// `N` unsigned bytes handled together. Comparisons give `0xFF` for true and `0` for false.
pub(crate) trait Lanes: Copy {
    /// Number of lanes.
    const N: usize;
    /// The first `N` bytes of `src`.
    fn load(src: &[u8]) -> Self;
    /// Writes the lanes to the first `N` bytes of `dst`.
    fn store(self, dst: &mut [u8]);
    /// Every lane set to `value`.
    fn splat(value: u8) -> Self;
    /// Lane-wise minimum.
    fn min(self, other: Self) -> Self;
    /// Lane-wise maximum.
    fn max(self, other: Self) -> Self;
    /// Saturating addition.
    fn add_sat(self, other: Self) -> Self;
    /// Saturating subtraction.
    fn sub_sat(self, other: Self) -> Self;
    /// Lane-wise `self > other`.
    fn gt(self, other: Self) -> Self;
    /// Bitwise and.
    fn and(self, other: Self) -> Self;
    /// Bitwise or.
    fn or(self, other: Self) -> Self;
    /// `true` when any lane is non-zero.
    fn any(self) -> bool;
}

#[inline(always)]
fn zip<const N: usize>(a: [u8; N], b: [u8; N], f: impl Fn(u8, u8) -> u8) -> [u8; N] {
    std::array::from_fn(|i| f(a[i], b[i]))
}

impl<const N: usize> Lanes for [u8; N] {
    const N: usize = N;

    #[inline(always)]
    fn load(src: &[u8]) -> Self {
        std::array::from_fn(|i| src[..N][i])
    }

    #[inline(always)]
    fn store(self, dst: &mut [u8]) {
        dst[..N].copy_from_slice(&self);
    }

    #[inline(always)]
    fn splat(value: u8) -> Self {
        [value; N]
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        zip(self, other, Ord::min)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        zip(self, other, Ord::max)
    }

    #[inline(always)]
    fn add_sat(self, other: Self) -> Self {
        zip(self, other, u8::saturating_add)
    }

    #[inline(always)]
    fn sub_sat(self, other: Self) -> Self {
        zip(self, other, u8::saturating_sub)
    }

    #[inline(always)]
    fn gt(self, other: Self) -> Self {
        zip(self, other, |a, b| if a > b { 0xFF } else { 0 })
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        zip(self, other, |a, b| a & b)
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        zip(self, other, |a, b| a | b)
    }

    #[inline(always)]
    fn any(self) -> bool {
        self.iter().fold(0, |all, v| all | v) != 0
    }
}

impl Lanes for u8x16 {
    const N: usize = 16;

    #[inline(always)]
    fn load(src: &[u8]) -> Self {
        let mut lanes = [0; 16];
        lanes.copy_from_slice(&src[..16]);
        u8x16::from_array(lanes)
    }

    #[inline(always)]
    fn store(self, dst: &mut [u8]) {
        dst[..16].copy_from_slice(&self.to_array());
    }

    #[inline(always)]
    fn splat(value: u8) -> Self {
        u8x16::splat(value)
    }

    #[inline(always)]
    fn min(self, other: Self) -> Self {
        u8x16::min(self, other)
    }

    #[inline(always)]
    fn max(self, other: Self) -> Self {
        u8x16::max(self, other)
    }

    #[inline(always)]
    fn add_sat(self, other: Self) -> Self {
        self.saturating_add(other)
    }

    #[inline(always)]
    fn sub_sat(self, other: Self) -> Self {
        self.saturating_sub(other)
    }

    #[inline(always)]
    fn gt(self, other: Self) -> Self {
        self.simd_gt(other)
    }

    #[inline(always)]
    fn and(self, other: Self) -> Self {
        self & other
    }

    #[inline(always)]
    fn or(self, other: Self) -> Self {
        self | other
    }

    #[inline(always)]
    fn any(self) -> bool {
        // `u8x16::any` looks at the top bit only; a strength can be below 128.
        self.simd_gt(u8x16::splat(0)).any()
    }
}
