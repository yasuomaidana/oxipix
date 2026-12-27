//! The cross-fade of two rows. On x86_64 the loop is compiled for AVX2 too and chosen at run time.

#![deny(unsafe_op_in_unsafe_fn)]

/// Bytes that are blended at once.
pub(super) const BLOCK: usize = 32;

/// How much of the upper row each byte of a block shows.
pub(super) type Alphas = [f32; BLOCK];

/// Blends the colours of `above` over those of `below` into `out`, opaque. All three are equally long rows of RGBA
/// pixels. `alphas` has the weights of every block of the row, or one block of weights for all of them.
pub(super) fn fade(out: &mut [u8], below: &[u8], above: &[u8], alphas: &[Alphas]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: the CPU reports AVX2, the only thing the function asks for.
        unsafe { fade_avx2(out, below, above, alphas) };
        return;
    }
    fade_blocks(out, below, above, alphas);
}

/// [`fade_blocks`], compiled for AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn fade_avx2(out: &mut [u8], below: &[u8], above: &[u8], alphas: &[Alphas]) {
    fade_blocks(out, below, above, alphas);
}

#[inline(always)]
fn fade_blocks(out: &mut [u8], below: &[u8], above: &[u8], alphas: &[Alphas]) {
    let step = usize::from(alphas.len() > 1);
    let (blocks, rest) = out.as_chunks_mut::<BLOCK>();
    let (below, rest_below) = below.as_chunks::<BLOCK>();
    let (above, rest_above) = above.as_chunks::<BLOCK>();
    let last = blocks.len();
    for (k, ((out, below), above)) in blocks.iter_mut().zip(below).zip(above).enumerate() {
        mix(out, below, above, &alphas[k * step]);
    }
    if !rest.is_empty() {
        mix(rest, rest_below, rest_above, &alphas[last * step]);
    }
}

/// One block, or the shorter one at the end of a row.
#[inline(always)]
fn mix(out: &mut [u8], below: &[u8], above: &[u8], alphas: &Alphas) {
    for (((out, b), a), alpha) in out.iter_mut().zip(below).zip(above).zip(alphas) {
        *out = ((1.0 - alpha) * f32::from(*b) + alpha * f32::from(*a)) as u8;
    }
    for pixel in out.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    /// Both compilations of the loop give the formula for every length, with one weight and with a ramp.
    #[rstest]
    #[case::one_weight(1)]
    #[case::a_ramp(5)]
    fn every_pixel_is_the_truncated_blend(#[case] blocks: usize) {
        let alphas: Vec<Alphas> = (0..blocks)
            .map(|k| std::array::from_fn(|i| ((k * BLOCK + i) / 4) as f32 / 41.0))
            .collect();
        let below: Vec<u8> = (0..160).map(|i| (i * 37 % 256) as u8).collect();
        let above: Vec<u8> = (0..160).map(|i| (i * 91 % 253) as u8).collect();
        for len in (0..=160).step_by(4) {
            let want: Vec<u8> = (0..len)
                .map(|i| {
                    let alpha = alphas[i / BLOCK % blocks][i % BLOCK];
                    let blend = (1.0 - alpha) * f32::from(below[i]) + alpha * f32::from(above[i]);
                    if i % 4 == 3 { 255 } else { blend as u8 }
                })
                .collect();
            for run in [fade, fade_blocks] {
                let mut out = vec![0; len];
                run(&mut out, &below[..len], &above[..len], &alphas);
                assert_eq!(out, want);
            }
        }
    }
}
