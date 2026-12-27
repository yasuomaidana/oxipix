//! The row loops of [`super::adaptive`]. On x86_64 they are compiled for AVX2 too and chosen at run time: the same safe
//! loops, which the compiler turns into vectors, except for the running sum, which it leaves one value at a time.

#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(not(target_arch = "x86_64"))]
pub(super) use super::adaptive::{compare, slide};
#[cfg(target_arch = "x86_64")]
pub(super) use x86::{compare, slide};

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::adaptive::{self, Column};
    use core::arch::x86_64::*;

    /// Whether the CPU runs AVX2.
    fn avx2() -> bool {
        is_x86_feature_detected!("avx2")
    }

    type Slide<T> = fn(&mut [T], &[u8], &[u8]);
    type Compare<T> = fn(&[T], &[u8], i16, &mut [i32], &mut [u8]);

    /// [`adaptive::slide`], compiled for AVX2 where the CPU has it.
    pub(in super::super) fn slide<T: Column>(columns: &mut [T], enters: &[u8], leaves: &[u8]) {
        // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2.
        let vector: Slide<T> = |c, e, l| unsafe { slide_avx2(c, e, l) };
        let run = if avx2() { vector } else { adaptive::slide };
        run(columns, enters, leaves);
    }

    #[target_feature(enable = "avx2")]
    fn slide_avx2<T: Column>(columns: &mut [T], enters: &[u8], leaves: &[u8]) {
        adaptive::slide(columns, enters, leaves);
    }

    /// [`adaptive::compare`], with AVX2 where the CPU has it.
    pub(in super::super) fn compare<T: Column>(
        columns: &[T],
        pixels: &[u8],
        offset: i16,
        sums: &mut [i32],
        out: &mut [u8],
    ) {
        // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2.
        let vector: Compare<T> = |c, p, o, s, out| unsafe { compare_avx2(c, p, o, s, out) };
        let run = if avx2() { vector } else { adaptive::compare };
        run(columns, pixels, offset, sums, out);
    }

    #[target_feature(enable = "avx2")]
    fn compare_avx2<T: Column>(
        columns: &[T],
        pixels: &[u8],
        offset: i16,
        sums: &mut [i32],
        out: &mut [u8],
    ) {
        let accumulate = |values: &mut [i32], total| accumulate_avx2(values, total);
        adaptive::compare_with(columns, pixels, offset, sums, out, accumulate);
    }

    /// [`adaptive::accumulate`], eight values at a time: they are added among themselves first, so that only one
    /// addition per block waits for the block before.
    #[target_feature(enable = "avx2")]
    fn accumulate_avx2(values: &mut [i32], total: i32) {
        let mut before = _mm256_set1_epi32(total);
        let (blocks, rest) = values.as_chunks_mut::<8>();
        for block in blocks {
            // SAFETY: a block is the 32 bytes read here.
            let steps = unsafe { _mm256_loadu_si256(block.as_ptr().cast()) };
            // Each half of the vector on its own: sums of up to two values, then of up to four.
            let pairs = _mm256_add_epi32(steps, _mm256_slli_si256::<4>(steps));
            let fours = _mm256_add_epi32(pairs, _mm256_slli_si256::<8>(pairs));
            // The last sum of the lower half goes to every value of the upper one, zero to the lower one.
            let lower = _mm256_permute2x128_si256::<0x08>(fours, fours);
            let sums = _mm256_add_epi32(fours, _mm256_shuffle_epi32::<0xff>(lower));
            let all = _mm256_add_epi32(sums, before);
            // SAFETY: a block is the 32 bytes written here.
            unsafe { _mm256_storeu_si256(block.as_mut_ptr().cast(), all) };
            let last = _mm256_permutevar8x32_epi32(sums, _mm256_set1_epi32(7));
            before = _mm256_add_epi32(before, last);
        }
        adaptive::accumulate(rest, _mm256_cvtsi256_si32(before));
    }
}

#[cfg(test)]
mod tests {
    use super::super::adaptive::{self, Column};
    use crate::testing::noise;
    use rstest::rstest;

    /// Compares both loops with the plain ones, for columns of `2 * radius + 1` pixels.
    fn check<T: Column + From<u16> + PartialEq + std::fmt::Debug>(width: u32, radius: usize) {
        let [enters, leaves, pixels] = [1, 2, 3].map(|seed| noise(width, 1, seed).into_raw());
        let side = 2 * radius + 1;
        // Every column stays between 0 and `255 * side`, also after a pixel came in and one went out.
        let column = |v: &u8| T::from(255 + u16::from(*v) * (side as u16 - 2));
        let padded = noise(width + 2 * radius as u32, 1, 4).into_raw();
        let mut fast: Vec<T> = padded.iter().map(column).collect();
        let mut slow = fast.clone();
        super::slide(&mut fast[radius..], &enters, &leaves);
        adaptive::slide(&mut slow[radius..], &enters, &leaves);
        assert_eq!(fast, slow, "{width}");
        for offset in [-256, -3, 0, 256] {
            let (mut sums, mut wanted_sums) = (vec![0; pixels.len()], vec![0; pixels.len()]);
            let (mut out, mut wanted) = (vec![1; pixels.len()], vec![2; pixels.len()]);
            super::compare(&fast, &pixels, offset, &mut sums, &mut out);
            adaptive::compare(&slow, &pixels, offset, &mut wanted_sums, &mut wanted);
            assert_eq!((sums, out), (wanted_sums, wanted), "{width} {offset}");
        }
    }

    /// Sixteen-bit columns up to the largest radius that uses them, 32-bit ones for any.
    #[rstest]
    #[case(1, check::<u16>)]
    #[case(12, check::<u16>)]
    #[case(90, check::<u16>)]
    #[case(12, check::<i32>)]
    #[case(120, check::<i32>)]
    fn the_vector_loops_equal_the_plain_ones(#[case] radius: usize, #[case] check: fn(u32, usize)) {
        for width in (1..70).chain([301]) {
            check(width, radius);
        }
    }
}
