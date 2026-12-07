//! The Carotene bilinear kernels of OpenCV 5.1 for 1- and 4-channel pictures: `f32` positions computed with
//! fused multiply-adds, a vertical blend to 8 bits first and a horizontal one second, both with 7-bit weights.

use super::for_each_band;
use super::{Picture, Size};
use std::mem::MaybeUninit;

/// Whether the Carotene kernel takes a resize that KleidiCV declined.
pub(crate) fn accepts(channels: usize, s: Size, d: Size) -> bool {
    match channels {
        1 => s.width >= 8 && d.width >= 8 && d.height >= 8,
        4 => s.width >= 2 && d.width >= 2 && d.height >= 8,
        _ => false,
    }
}

/// Positions of an axis: `fma(i, 1/ratio, 0.5/ratio - 0.5)` in `f32`.
fn positions(source: usize, target: usize) -> Vec<f32> {
    let step = (1.0 / (target as f64 / source as f64)) as f32;
    let offset = 0.5 * step - 0.5;
    (0..target)
        .map(|i| (i as f32).mul_add(step, offset))
        .collect()
}

/// Rows `low` and `high` (clamped) and the weight of `low` out of 128 for each destination row.
fn vertical_taps(source: usize, target: usize) -> Vec<(usize, usize, i32)> {
    let last = source as i32 - 1;
    positions(source, target)
        .into_iter()
        .map(|p| {
            let low = p.floor() as i32;
            let high = low + 1;
            let weight = ((high as f32 - p) * 128.0) as i32;
            (low.clamp(0, last) as usize, high.min(last) as usize, weight)
        })
        .collect()
}

/// Columns `low` and `high` (clamped) and the weight of `low` out of 128 for each destination column.
fn horizontal_taps(source: usize, target: usize) -> Vec<(usize, usize, i32)> {
    let last = source as i32 - 1;
    positions(source, target)
        .into_iter()
        .map(|p| {
            let truncated = p as i32;
            let high = truncated + i32::from((truncated as f32) < p);
            let weight = ((high as f32 - p) * 128.0) as i32;
            (
                (high - 1).clamp(0, last) as usize,
                high.min(last) as usize,
                weight,
            )
        })
        .collect()
}

/// Resizes `source` into `out` with the Carotene kernels.
pub(crate) fn resize_into(source: Picture, out: &mut [MaybeUninit<u8>], target: Size) {
    if source.channels == 1 {
        run::<1>(source, out, target);
    } else {
        run::<4>(source, out, target);
    }
}

fn run<const C: usize>(source: Picture, out: &mut [MaybeUninit<u8>], target: Size) {
    let columns = horizontal_taps(source.size.width, target.width);
    let rows = vertical_taps(source.size.height, target.height);
    let stride = source.size.width * C;
    let row_len = target.width * C;
    for_each_band(out, row_len, |first, band| {
        let mut blended = vec![0u8; stride];
        for (k, row) in band.chunks_exact_mut(row_len).enumerate() {
            let (low, high, weight) = rows[first + k];
            let top = &source.data[low * stride..][..stride];
            let bottom = &source.data[high * stride..][..stride];
            for (v, (t, b)) in blended.iter_mut().zip(top.iter().zip(bottom)) {
                *v = ((i32::from(*t) * weight + i32::from(*b) * (128 - weight) + 64) >> 7) as u8;
            }
            let pixels = blended.as_chunks::<C>().0;
            for (o, &(lo, hi, w)) in row.as_chunks_mut::<C>().0.iter_mut().zip(&columns) {
                for c in 0..C {
                    let sum = i32::from(pixels[lo][c]) * w + i32::from(pixels[hi][c]) * (128 - w);
                    o[c].write(((sum + 64) >> 7) as u8);
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn size(width: usize, height: usize) -> Size {
        Size { width, height }
    }

    #[rstest]
    #[case(1, (8, 20), (8, 8), true)]
    #[case(1, (7, 20), (8, 8), false)]
    #[case(1, (8, 20), (7, 8), false)]
    #[case(1, (8, 20), (8, 7), false)]
    #[case(4, (2, 20), (2, 8), true)]
    #[case(4, (1, 20), (2, 8), false)]
    #[case(4, (2, 20), (1, 8), false)]
    #[case(4, (2, 20), (2, 7), false)]
    #[case(2, (20, 20), (10, 10), false)]
    #[case(3, (20, 20), (10, 10), false)]
    fn the_kernel_takes_only_what_it_can(
        #[case] channels: usize,
        #[case] source: (usize, usize),
        #[case] target: (usize, usize),
        #[case] taken: bool,
    ) {
        let (s, d) = (size(source.0, source.1), size(target.0, target.1));
        assert_eq!(accepts(channels, s, d), taken);
    }

    #[test]
    fn taps_follow_the_fused_positions() {
        // 10 -> 5: the position of destination 0 is 0.5, so rows 0 and 1 share it equally.
        assert_eq!(vertical_taps(10, 5)[0], (0, 1, 64));
        // Source position 2.5 for destination 1: columns 2 and 3.
        assert_eq!(horizontal_taps(10, 5)[1], (2, 3, 64));
        // An exact position takes the column itself: 20 -> 10 puts destination 0 at 0.5 and 1 at 2.5.
        let t = horizontal_taps(8, 8);
        assert_eq!(t[3], (2, 3, 0));
        assert_eq!(t[0], (0, 0, 0));
    }

    #[test]
    fn a_uniform_picture_stays_uniform_in_both_channel_counts() {
        for channels in [1, 4] {
            let data = vec![200u8; 31 * 29 * channels];
            let source = Picture {
                data: &data,
                size: size(31, 29),
                channels,
            };
            let out = super::super::simd::filled(11 * 17 * channels, |buf| {
                resize_into(source, buf, size(11, 17));
            });
            assert!(out.iter().all(|v| *v == 200));
        }
    }
}
