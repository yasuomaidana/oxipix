//! The cross-fade of two rows. On x86_64 the loop is compiled for AVX2 too and chosen at run time.

use super::canvas::Strip;

/// Bytes that are blended at once.
const BLOCK: usize = 32;

/// How much of the upper row each byte of a block shows, from 0 to 1.
pub(crate) struct Alphas([f32; BLOCK]);

impl Alphas {
    /// The weights `depth(byte) / overlap` of a block, at most 1.
    fn new(overlap: usize, depth: impl Fn(usize) -> usize) -> Self {
        // `min` also turns the NaN of an empty overlap into a 1.
        Self(std::array::from_fn(|byte| {
            (depth(byte) as f32 / overlap as f32).min(1.0)
        }))
    }

    /// The same weight, `depth / overlap`, for a whole row.
    pub(crate) fn even(depth: usize, overlap: usize) -> [Self; 1] {
        [Self::new(overlap, |_| depth)]
    }

    /// Weights for a row of `overlap` pixels that grow with every pixel.
    pub(crate) fn ramp(overlap: usize) -> Vec<Self> {
        (0..(overlap * 4).div_ceil(BLOCK))
            .map(|k| Self::new(overlap, |byte| (k * BLOCK + byte) / 4))
            .collect()
    }
}

/// Writes the colours of `above` blended over those of `below`, opaque. Both are equally long rows of RGBA pixels.
/// `alphas` has the weights of every block of the row, or one block of weights for all of them.
#[cfg(target_arch = "x86_64")]
pub(crate) fn fade(strip: &mut Strip, below: &[u8], above: &[u8], alphas: &[Alphas]) {
    type Fade = fn(&mut Strip, &[u8], &[u8], &[Alphas]);
    // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2, the only thing it asks for.
    let vector: Fade = |s, b, a, w| unsafe { fade_avx2(s, b, a, w) };
    let avx2 = is_x86_feature_detected!("avx2");
    let run = if avx2 { vector } else { fade_blocks };
    run(strip, below, above, alphas);
}

#[cfg(not(target_arch = "x86_64"))]
pub(crate) use fade_blocks as fade;

/// [`fade_blocks`], compiled for AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fade_avx2(strip: &mut Strip, below: &[u8], above: &[u8], alphas: &[Alphas]) {
    fade_blocks(strip, below, above, alphas);
}

/// The loop behind `fade`, for whatever the function around it is compiled for.
#[inline(always)]
pub(crate) fn fade_blocks(strip: &mut Strip, below: &[u8], above: &[u8], alphas: &[Alphas]) {
    let (blocks_below, rest_below) = below.as_chunks::<BLOCK>();
    let (blocks_above, rest_above) = above.as_chunks::<BLOCK>();
    let blocks = blocks_below.iter().zip(blocks_above);
    // Two loops, because the compiler keeps a weight that stays the same in a register. Not `for_each`: it is a
    // function of its own, which the compiler does not build for AVX2 when the function around it is.
    if let [alphas] = alphas {
        for (below, above) in blocks {
            strip.copy(&mix(below, above, alphas));
        }
    } else {
        for ((below, above), alphas) in blocks.zip(alphas) {
            strip.copy(&mix(below, above, alphas));
        }
    }
    if let (false, Some(alphas)) = (rest_below.is_empty(), alphas.last()) {
        let (mut below, mut above) = ([0; BLOCK], [0; BLOCK]);
        below[..rest_below.len()].copy_from_slice(rest_below);
        above[..rest_above.len()].copy_from_slice(rest_above);
        strip.copy(&mix(&below, &above, alphas)[..rest_below.len()]);
    }
}

/// Sets the opacity of all pixels in `bytes` to 255.
#[inline(always)]
pub(crate) fn make_opaque(bytes: &mut [u8]) {
    for pixel in bytes.as_chunks_mut::<4>().0 {
        *pixel = (u32::from_le_bytes(*pixel) | 0xff00_0000).to_le_bytes();
    }
}

/// `(1 - alpha) * below + alpha * above`, rounded down, with an opacity of 255.
#[inline(always)]
fn mix(below: &[u8; BLOCK], above: &[u8; BLOCK], alphas: &Alphas) -> [u8; BLOCK] {
    let mut out = [0; BLOCK];
    for (((out, b), a), alpha) in out.iter_mut().zip(below).zip(above).zip(&alphas.0) {
        let blend = (1.0 - alpha) * f32::from(*b) + alpha * f32::from(*a);
        // SAFETY: `Alphas::new`, the only way to make one, gives weights from 0 to 1, so the blend of two bytes is a
        // number from 0 to 255 plus a rounding error far below 1, which an `i32` holds.
        *out = unsafe { blend.to_int_unchecked::<i32>() } as u8;
    }
    make_opaque(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::canvas::paint;
    use rstest::rstest;

    /// Both compilations of the loop give the formula for every length, with one weight and with a ramp.
    #[rstest]
    #[case::one_weight(|_| Alphas::even(13, 41).into(), |_, _| 13.0 / 41.0)]
    #[case::a_ramp(Alphas::ramp, |x, width| x as f32 / width as f32)]
    fn every_pixel_is_the_truncated_blend(
        #[case] alphas: fn(usize) -> Vec<Alphas>,
        #[case] alpha: fn(usize, usize) -> f32,
    ) {
        let below: Vec<u8> = (0..160).map(|i| (i * 37 % 256) as u8).collect();
        let above: Vec<u8> = (0..160).map(|i| (i * 91 % 253) as u8).collect();
        for width in 1..=40 {
            let blend = |i: usize| {
                let alpha = alpha(i / 4, width);
                let v = (1.0 - alpha) * f32::from(below[i]) + alpha * f32::from(above[i]);
                if i % 4 == 3 { 255 } else { v as u8 }
            };
            let want: Vec<u8> = (0..width * 4).map(blend).collect();
            for run in [fade, fade_blocks] {
                let (below, above) = (&below[..width * 4], &above[..width * 4]);
                let out = paint((width as u32, 1), |_, strip| {
                    run(strip, below, above, &alphas(width));
                });
                assert_eq!(out.into_raw(), want);
            }
        }
    }

    #[test]
    fn weights_are_numbers_up_to_one_whatever_the_overlap() {
        assert_eq!(Alphas::even(0, 0)[0].0, [1.0; BLOCK]);
        assert_eq!(Alphas::even(9, 3)[0].0, [1.0; BLOCK]);
        assert!(Alphas::ramp(0).is_empty());
    }
}
