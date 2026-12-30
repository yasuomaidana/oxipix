//! A weighted sum of byte runs, one vector of bytes at a time: the inner loop of the blur windows whose number of
//! taps is only known at run time (`blur::wide`).
//!
//! The loop is written with the instructions of each CPU. Left to the compiler as plain loops, it was vector code
//! or byte-by-byte code depending on how the crate was split into codegen units: seven times slower with the
//! default profile than with one unit. `cv::GaussianBlur` writes its 8-bit rows the same way
//! (`hlineSmoothONa_yzy_a`): widen the bytes, add the two taps that share a weight, one 16-bit multiply for both.

use crate::bands::OutBuf;

/// Pairs of taps in the widest window, of 33 taps.
pub(in crate::filter) const MAX_PAIRS: usize = 16;

/// What the loop needs of one instruction set: `BYTES` bytes at a time, as sums of 16 bits.
///
/// # Safety
///
/// Every function may only run on a CPU that has the instructions of the set, and the pointers it gets must be
/// valid for `BYTES` bytes.
pub(in crate::filter) trait Lanes {
    /// Bytes of one step.
    const BYTES: usize;
    /// One 16-bit sum for each byte of a step.
    type Sums: Copy;
    /// One weight for every sum.
    type Weight: Copy;

    /// `weight` for every sum.
    unsafe fn weight(weight: u16) -> Self::Weight;

    /// The sums before the first tap: the half that rounds the division by 256.
    unsafe fn half() -> Self::Sums;

    /// The bytes at `from`.
    unsafe fn one(from: *const u8) -> Self::Sums;

    /// The bytes at `a` plus those at `b`.
    unsafe fn two(a: *const u8, b: *const u8) -> Self::Sums;

    /// `sums + values * weight`, in 16 bits.
    unsafe fn add(sums: Self::Sums, values: Self::Sums, weight: Self::Weight) -> Self::Sums;

    /// Writes `sums / 256` to the bytes at `to`.
    unsafe fn store(to: *mut u8, sums: Self::Sums);
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::Lanes;
    use std::arch::aarch64::*;

    /// NEON: the low and the high eight of 16 bytes.
    pub(in crate::filter) struct Neon;

    impl Lanes for Neon {
        const BYTES: usize = 16;
        type Sums = [uint16x8_t; 2];
        type Weight = uint16x8_t;

        #[inline(always)]
        unsafe fn weight(weight: u16) -> uint16x8_t {
            // SAFETY: the caller's contract.
            unsafe { vdupq_n_u16(weight) }
        }

        #[inline(always)]
        unsafe fn half() -> [uint16x8_t; 2] {
            // SAFETY: the caller's contract.
            unsafe { [vdupq_n_u16(128); 2] }
        }

        #[inline(always)]
        unsafe fn one(from: *const u8) -> [uint16x8_t; 2] {
            // SAFETY: the caller's contract.
            unsafe {
                let bytes = vld1q_u8(from);
                [vmovl_u8(vget_low_u8(bytes)), vmovl_high_u8(bytes)]
            }
        }

        #[inline(always)]
        unsafe fn two(a: *const u8, b: *const u8) -> [uint16x8_t; 2] {
            // SAFETY: the caller's contract.
            unsafe {
                let (a, b) = (vld1q_u8(a), vld1q_u8(b));
                [
                    vaddl_u8(vget_low_u8(a), vget_low_u8(b)),
                    vaddl_high_u8(a, b),
                ]
            }
        }

        #[inline(always)]
        unsafe fn add(
            sums: [uint16x8_t; 2],
            values: [uint16x8_t; 2],
            weight: uint16x8_t,
        ) -> [uint16x8_t; 2] {
            // SAFETY: the caller's contract.
            unsafe {
                [
                    vmlaq_u16(sums[0], values[0], weight),
                    vmlaq_u16(sums[1], values[1], weight),
                ]
            }
        }

        #[inline(always)]
        unsafe fn store(to: *mut u8, sums: [uint16x8_t; 2]) {
            // SAFETY: the caller's contract.
            unsafe {
                vst1q_u8(
                    to,
                    vshrn_high_n_u16::<8>(vshrn_n_u16::<8>(sums[0]), sums[1]),
                )
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(in crate::filter) use neon::Neon;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Lanes;
    use std::arch::x86_64::*;

    /// The [`Lanes`] `$name` of `$bytes` bytes in the vector `$vector`.
    ///
    /// The bytes at even places are the 16-bit lanes of the first vector and those at odd places the lanes of the
    /// second: a mask and a shift, where widening the bytes in order takes two shuffles for every load.
    macro_rules! lanes {
        ($(#[$doc:meta])* $name:ident, $bytes:literal, $vector:ty: $load:ident $store:ident $set1:ident
         $and:ident $andnot:ident $or:ident $shift:ident $add:ident $mul:ident) => {
            $(#[$doc])*
            pub(in crate::filter) struct $name;

            impl Lanes for $name {
                const BYTES: usize = $bytes;
                type Sums = [$vector; 2];
                type Weight = $vector;

                #[inline(always)]
                unsafe fn weight(weight: u16) -> $vector {
                    // SAFETY: the caller's contract.
                    unsafe { $set1(weight.cast_signed()) }
                }

                #[inline(always)]
                unsafe fn half() -> [$vector; 2] {
                    // SAFETY: the caller's contract.
                    unsafe { [$set1(128); 2] }
                }

                #[inline(always)]
                unsafe fn one(from: *const u8) -> [$vector; 2] {
                    // SAFETY: the caller's contract; the load needs no alignment.
                    unsafe {
                        let bytes = $load(from.cast());
                        [$and(bytes, $set1(0xff)), $shift::<8>(bytes)]
                    }
                }

                #[inline(always)]
                unsafe fn two(a: *const u8, b: *const u8) -> [$vector; 2] {
                    // SAFETY: the caller's contract.
                    unsafe {
                        let (a, b) = (Self::one(a), Self::one(b));
                        [$add(a[0], b[0]), $add(a[1], b[1])]
                    }
                }

                #[inline(always)]
                unsafe fn add(sums: [$vector; 2], values: [$vector; 2], weight: $vector) -> [$vector; 2] {
                    // SAFETY: the caller's contract.
                    unsafe {
                        let (even, odd) = ($mul(values[0], weight), $mul(values[1], weight));
                        [$add(sums[0], even), $add(sums[1], odd)]
                    }
                }

                #[inline(always)]
                unsafe fn store(to: *mut u8, sums: [$vector; 2]) {
                    // SAFETY: the caller's contract; the store needs no alignment.
                    unsafe {
                        // The high byte of an odd sum is already at its place.
                        let odd = $andnot($set1(0xff), sums[1]);
                        $store(to.cast(), $or($shift::<8>(sums[0]), odd));
                    }
                }
            }
        };
    }

    lanes!(
        /// SSE2, which every x86-64 CPU has: 16 bytes.
        Sse2, 16, __m128i: _mm_loadu_si128 _mm_storeu_si128 _mm_set1_epi16
        _mm_and_si128 _mm_andnot_si128 _mm_or_si128 _mm_srli_epi16 _mm_add_epi16 _mm_mullo_epi16
    );
    lanes!(
        /// AVX2, for the CPUs that report it at run time: 32 bytes.
        Avx2, 32, __m256i: _mm256_loadu_si256 _mm256_storeu_si256 _mm256_set1_epi16
        _mm256_and_si256 _mm256_andnot_si256 _mm256_or_si256 _mm256_srli_epi16 _mm256_add_epi16 _mm256_mullo_epi16
    );
}

#[cfg(target_arch = "x86_64")]
pub(in crate::filter) use x86::{Avx2, Sse2};

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod plain {
    use super::Lanes;

    /// Arrays, for the compiler to turn into what the target has: 16 bytes.
    pub(in crate::filter) struct Plain;

    impl Lanes for Plain {
        const BYTES: usize = 16;
        type Sums = [u16; 16];
        type Weight = u16;

        #[inline(always)]
        unsafe fn weight(weight: u16) -> u16 {
            weight
        }

        #[inline(always)]
        unsafe fn half() -> [u16; 16] {
            [128; 16]
        }

        #[inline(always)]
        unsafe fn one(from: *const u8) -> [u16; 16] {
            // SAFETY: the caller's contract; an array of bytes needs no alignment.
            unsafe { from.cast::<[u8; 16]>().read() }.map(u16::from)
        }

        #[inline(always)]
        unsafe fn two(a: *const u8, b: *const u8) -> [u16; 16] {
            // SAFETY: the caller's contract.
            let (a, b) = unsafe { (Self::one(a), Self::one(b)) };
            std::array::from_fn(|i| a[i] + b[i])
        }

        #[inline(always)]
        unsafe fn add(sums: [u16; 16], values: [u16; 16], weight: u16) -> [u16; 16] {
            std::array::from_fn(|i| sums[i].wrapping_add(values[i].wrapping_mul(weight)))
        }

        #[inline(always)]
        unsafe fn store(to: *mut u8, sums: [u16; 16]) {
            // SAFETY: the caller's contract.
            unsafe {
                to.cast::<[u8; 16]>()
                    .write(sums.map(|sum| (sum >> 8) as u8))
            }
        }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(in crate::filter) use plain::Plain;

/// The symmetric weights of a window, ready for the instructions of `L`: at most 33 of them.
///
/// There is one for each CPU that has the instructions of `L`, as [`Weights::new`] asks: whoever holds one may run
/// them.
pub(in crate::filter) struct Weights<'a, L: Lanes> {
    weights: &'a [u16],
    /// The weights from the first to the middle one; the places after it are not read.
    lanes: [L::Weight; MAX_PAIRS + 1],
}

impl<'a, L: Lanes> Weights<'a, L> {
    /// # Safety
    ///
    /// The CPU must have the instructions of `L`.
    ///
    /// # Panics
    ///
    /// Panics when `weights` are not an odd number of at most 33.
    #[inline(always)]
    pub(in crate::filter) unsafe fn new(weights: &'a [u16]) -> Self {
        let pairs = weights.len() / 2;
        assert!(weights.len() == 2 * pairs + 1 && pairs <= MAX_PAIRS);
        // SAFETY: the caller's contract, here and in the loop.
        let mut lanes = [unsafe { L::weight(0) }; MAX_PAIRS + 1];
        // Not `from_fn`: a closure that is not inlined is compiled without the instructions of `L`.
        for (lane, weight) in lanes.iter_mut().zip(&weights[..=pairs]) {
            *lane = unsafe { L::weight(*weight) };
        }
        Self { weights, lanes }
    }

    /// `out[i] = (sum of weights[t] * data[starts[t] + i] + 128) >> 8`.
    ///
    /// Several steps at a time, 64 bytes, so that going through the taps costs less for each byte. The bytes
    /// after the last whole step are one more step, which ends with `out` and repeats some bytes, so no byte of
    /// an output of at least a step is computed on its own. Every byte of `out` is written, and none is read: it
    /// may be memory that nothing has written yet.
    ///
    /// # Panics
    ///
    /// Panics when `starts` has not a start for each weight, or when a tap would read past `data`.
    #[inline(always)]
    pub(in crate::filter) fn combine<'b>(
        &self,
        data: &[u8],
        starts: &[usize],
        mut out: OutBuf<'b>,
    ) -> &'b mut [u8] {
        let n = out.len();
        let room = data.len().checked_sub(n);
        assert!(starts.len() == self.weights.len());
        assert!(starts.iter().all(|s| room.is_some_and(|room| *s <= room)));
        if n < L::BYTES {
            return few(data, starts, self.weights, out);
        }
        let run = Run::<L> {
            data: data.as_ptr(),
            starts: starts.as_ptr(),
            lanes: self.lanes.as_ptr(),
            pairs: starts.len() / 2,
            out: out.as_mut_ptr(),
        };
        let mut at = 0;
        // SAFETY: every step is inside `out`, as its condition says, and by the check above every tap of it is
        // inside `data`; these weights were made on a CPU that has the instructions of `L`. The steps write
        // every byte of `out`.
        unsafe {
            // 64 bytes for each round through the taps, which is two steps of 32 bytes or four of 16.
            while L::BYTES < 32 && at + 4 * L::BYTES <= n {
                run.step::<4>(at);
                at += 4 * L::BYTES;
            }
            while at + 2 * L::BYTES <= n {
                run.step::<2>(at);
                at += 2 * L::BYTES;
            }
            if at + L::BYTES <= n {
                run.step::<1>(at);
                at += L::BYTES;
            }
            if at < n {
                run.step::<1>(n - L::BYTES);
            }
            out.assume_init()
        }
    }
}

/// What every step of [`Weights::combine`] reads.
struct Run<L: Lanes> {
    data: *const u8,
    /// Where each of the `2 * pairs + 1` taps starts in the data.
    starts: *const usize,
    /// The `pairs + 1` weights from the first to the middle one.
    lanes: *const L::Weight,
    pairs: usize,
    out: *mut u8,
}

impl<L: Lanes> Run<L> {
    /// The `K * L::BYTES` output bytes from byte `at`.
    ///
    /// # Safety
    ///
    /// The CPU must have the instructions of `L`, `starts` and `lanes` must be as long as their fields say,
    /// `at + K * L::BYTES` bytes must be writable at `out`, and as many readable at `data` after the start of
    /// every tap.
    #[inline(always)]
    unsafe fn step<const K: usize>(&self, at: usize) {
        let pairs = self.pairs;
        // SAFETY: the caller's contract covers the starts and the weights, every load and every store.
        unsafe {
            let data = self.data.add(at);
            let (centre, weight) = (data.add(*self.starts.add(pairs)), *self.lanes.add(pairs));
            // Loops, and no closure: one that is not inlined is compiled without the instructions of `L`.
            let mut sums = [L::half(); K];
            for (k, sum) in sums.iter_mut().enumerate() {
                *sum = L::add(*sum, L::one(centre.add(k * L::BYTES)), weight);
            }
            for t in 0..pairs {
                let near = data.add(*self.starts.add(t));
                let far = data.add(*self.starts.add(2 * pairs - t));
                let weight = *self.lanes.add(t);
                for (k, sum) in sums.iter_mut().enumerate() {
                    let pair = L::two(near.add(k * L::BYTES), far.add(k * L::BYTES));
                    *sum = L::add(*sum, pair, weight);
                }
            }
            for (k, sum) in sums.into_iter().enumerate() {
                L::store(self.out.add(at + k * L::BYTES), sum);
            }
        }
    }
}

/// [`Weights::combine`] for an output shorter than a step, byte by byte.
fn few<'a>(data: &[u8], starts: &[usize], weights: &[u16], out: OutBuf<'a>) -> &'a mut [u8] {
    out.write_rows(1, |i, byte| {
        let taps = weights.iter().zip(starts);
        let sum = taps.fold(128u16, |sum, (weight, start)| {
            sum.wrapping_add(weight.wrapping_mul(data[start + i].into()))
        });
        byte.fill_zeroed(|byte| byte[0] = (sum >> 8) as u8)
    })
}
