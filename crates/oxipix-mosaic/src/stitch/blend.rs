//! Rows of RGBA pixels taken from one, two or more layers, always opaque.

use crate::simd::canvas::Strip;
use crate::simd::fade::make_opaque;

/// Bytes that are computed at once.
const BLOCK: usize = 64;

/// The pixels of one frame and how much each of them counts.
pub(super) struct Layer<'a> {
    pub(super) pixels: &'a [u8],
    /// One weight for every byte of `pixels`, above 0.
    pub(super) weights: &'a [f32],
    /// No weight counts for more than this, which is above 0 too.
    pub(super) limit: f32,
}

/// The block of `values` that starts at `at`, filled up with zeroes behind their end.
#[inline(always)]
fn block<T: Copy + Default>(values: &[T], at: usize) -> [T; BLOCK] {
    let values = &values[at..];
    if let Some(block) = values.first_chunk() {
        return *block;
    }
    let mut block = [T::default(); BLOCK];
    block[..values.len()].copy_from_slice(values);
    block
}

/// Writes `len` bytes of opaque pixels; `compute` gives the block that starts at the byte it is called with.
#[inline(always)]
fn write_blocks(strip: &mut Strip, len: usize, compute: impl Fn(usize) -> [u8; BLOCK]) {
    for at in (0..len).step_by(BLOCK) {
        let mut out = compute(at);
        make_opaque(&mut out);
        if len - at >= BLOCK {
            strip.copy(&out);
        } else {
            strip.copy(&out[..len - at]);
        }
    }
}

/// Writes the colours of `pixels`.
pub(super) fn copy_opaque(strip: &mut Strip, pixels: &[u8]) {
    write_blocks(strip, pixels.len(), |at| block(pixels, at));
}

/// Writes the mean of two equally long rows, halves rounded up: what [`blend`] gives for two weights of 1.
pub(super) fn average(strip: &mut Strip, a: &[u8], b: &[u8]) {
    write_blocks(strip, a.len(), |at| {
        let (mut out, b) = (block(a, at), block(b, at));
        for (a, b) in out.iter_mut().zip(&b) {
            *a = ((u16::from(*a) + u16::from(*b) + 1) >> 1) as u8;
        }
        out
    });
}

/// Writes `len` bytes of the weighted mean of `layers`, which are all that long. The sums are taken in their order.
pub(super) fn blend(strip: &mut Strip, len: usize, layers: &[Layer]) {
    write_blocks(strip, len, |at| {
        let (mut colour, mut total) = ([0f32; BLOCK], [0f32; BLOCK]);
        for layer in layers {
            let (pixels, weights) = (block(layer.pixels, at), block(layer.weights, at));
            for i in 0..BLOCK {
                // Not `f32::min`, whose care for NaN costs two more instructions on x86_64.
                let limited = weights[i] < layer.limit;
                let weight = if limited { weights[i] } else { layer.limit };
                total[i] += weight;
                colour[i] += weight * f32::from(pixels[i]);
            }
        }
        std::array::from_fn(|i| (colour[i] * (1.0 / total[i]) + 0.5) as u8)
    });
}

/// Weighted red, green and blue of one pixel added up, and the sum of the weights.
pub(super) type Sum = [f32; 4];

/// Adds the pixels of `layer` to `sums`, which has one entry for each of them.
pub(super) fn accumulate(sums: &mut [Sum], layer: &Layer) {
    let pixels = layer.pixels.as_chunks::<4>().0;
    let weights = layer.weights.as_chunks::<4>().0;
    for ((sum, pixel), weight) in sums.iter_mut().zip(pixels).zip(weights) {
        let limited = weight[0] < layer.limit;
        let weight = if limited { weight[0] } else { layer.limit };
        let [r, g, b, _] = pixel.map(f32::from);
        for (sum, value) in sum.iter_mut().zip([r, g, b, 1.0]) {
            *sum += weight * value;
        }
    }
}

/// Writes the weighted means that `sums` stand for: what [`blend`] gives for the same layers in the same order, and
/// white where nothing was added.
pub(super) fn write_means(strip: &mut Strip, sums: &[Sum]) {
    write_blocks(strip, sums.len() * 4, |at| {
        let mut out = [255; BLOCK];
        for (pixel, sum) in out.as_chunks_mut::<4>().0.iter_mut().zip(&sums[at / 4..]) {
            if sum[3] > 0.0 {
                let scale = 1.0 / sum[3];
                *pixel = sum.map(|v| (v * scale + 0.5) as u8);
            }
        }
        out
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::canvas::paint;

    /// The two short cuts give what the weights give, for every pair of bytes and for rows that end inside a block.
    #[test]
    fn full_weights_and_single_layers_need_no_weights() {
        let a: Vec<u8> = (0..1 << 16).map(|i| (i >> 8) as u8).collect();
        let b: Vec<u8> = (0..1 << 16).map(|i| i as u8).collect();
        let ones = vec![1.0; a.len()];
        let layer = |pixels, limit| Layer {
            pixels,
            weights: &ones,
            limit,
        };
        for len in [a.len(), 1020, 516, 4] {
            let (a, b) = (&a[..len], &b[..len]);
            let row = |work: &(dyn Fn(&mut Strip) + Sync)| {
                paint((len as u32 / 4, 1), |_, strip| work(strip)).into_raw()
            };
            let mean = row(&|strip| average(strip, a, b));
            let both = [layer(a, 1.0), layer(b, 1.0)];
            assert_eq!(mean, row(&|strip| blend(strip, len, &both)));
            let copy = row(&|strip| copy_opaque(strip, b));
            for limit in [1.0, 23.0 / 24.0, 1.0 / 3.0, 1.0 / u32::MAX as f32] {
                assert_eq!(copy, row(&|strip| blend(strip, len, &[layer(b, limit)])));
            }
        }
    }
}
