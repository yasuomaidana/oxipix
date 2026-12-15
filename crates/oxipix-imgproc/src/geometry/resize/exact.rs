//! `INTER_LINEAR_EXACT` of 8-bit pictures: `f64` positions, 8-bit weights, a horizontal pass kept in 16 bits
//! and one rounding after the vertical blend. Unlike `INTER_LINEAR`, every build of OpenCV produces the same
//! bytes; it is what `cv::ORB` builds its pyramid with.

use super::for_each_band;
use super::simd::OutBuf;
use super::{Picture, RowCache, Size};

/// The two source pixels (or rows) of one destination position and the weight of the second, of 256.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tap {
    pub(crate) first: usize,
    pub(crate) second: usize,
    pub(crate) weight: u16,
}

/// The taps of an axis resized from `source` to `target` pixels. Positions outside the picture repeat the edge.
pub(crate) fn taps(source: usize, target: usize) -> Vec<Tap> {
    let scale = 1.0 / (target as f64 / source as f64);
    (0..target)
        .map(|d| {
            let position = scale * (d as f64 + 0.5) - 0.5;
            let index = position.floor();
            let edge = |at| Tap {
                first: at,
                second: at,
                weight: 0,
            };
            if index < 0.0 {
                edge(0)
            } else if index as usize >= source - 1 {
                edge(source - 1)
            } else {
                Tap {
                    first: index as usize,
                    second: index as usize + 1,
                    weight: ((position - index) * 256.0).round_ties_even() as u16,
                }
            }
        })
        .collect()
}

/// The taps of one axis as `[first, second, weight]` words, for the GPU kernel.
#[must_use]
pub fn exact_axis(source: usize, target: usize) -> Vec<u32> {
    taps(source, target)
        .iter()
        .flat_map(|t| [t.first as u32, t.second as u32, u32::from(t.weight)])
        .collect()
}

/// `first * (256 - weight) + second * weight`, which is at most `255 * 256`.
fn blend(first: u16, second: u16, weight: u16) -> u16 {
    first * (256 - weight) + second * weight
}

/// Resamples one source row of `C`-channel pixels to `columns.len()` pixels.
fn resample<const C: usize>(line: &[u8], columns: &[Tap], out: &mut [u16]) {
    for (pixel, tap) in out.as_chunks_mut::<C>().0.iter_mut().zip(columns) {
        let at = |i: usize| &line[i * C..][..C];
        for ((o, &a), &b) in pixel.iter_mut().zip(at(tap.first)).zip(at(tap.second)) {
            *o = blend(u16::from(a), u16::from(b), tap.weight);
        }
    }
}

/// [`resample`] for 1 to 4 channels.
fn horizontal(line: &[u8], columns: &[Tap], channels: usize, out: &mut [u16]) {
    let by_channels = [resample::<1>, resample::<2>, resample::<3>, resample::<4>];
    by_channels[channels - 1](line, columns, out);
}

/// Blends two resampled rows into bytes, rounding once.
fn vertical<'a>(top: &[u16], bottom: &[u16], weight: u16, out: OutBuf<'a>) -> &'a mut [u8] {
    let (top, bottom) = (&top[..out.len()], &bottom[..out.len()]);
    let (w0, w1) = (u32::from(256 - weight), u32::from(weight));
    out.zip_from(top, bottom, |a, b| {
        ((u32::from(a) * w0 + u32::from(b) * w1 + (1 << 15)) >> 16) as u8
    })
}

/// Resizes `source` into `out` like `cv::resize(..., INTER_LINEAR_EXACT)`.
pub(crate) fn resize_into<'a>(source: Picture, out: OutBuf<'a>, target: Size) -> &'a mut [u8] {
    let columns = taps(source.size.width, target.width);
    let rows = taps(source.size.height, target.height);
    let (channels, row_len) = (source.channels, target.width * source.channels);
    let stride = source.size.width * channels;
    for_each_band(out, row_len, |first, band| {
        let mut cache = RowCache::<u16>::new(row_len);
        band.write_rows(row_len, |k, row| {
            let tap = rows[first + k];
            let fill = |index: usize, buffer: &mut [u16]| {
                horizontal(
                    &source.data[index * stride..][..stride],
                    &columns,
                    channels,
                    buffer,
                );
            };
            let (top, bottom) = cache.pair(tap.first, tap.second, fill);
            vertical(top, bottom, tap.weight, row)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tap(first: usize, second: usize, weight: u16) -> Tap {
        Tap {
            first,
            second,
            weight,
        }
    }

    #[test]
    fn taps_repeat_the_edges_and_weigh_the_fraction() {
        let t = taps(10, 20);
        assert_eq!(t[0], tap(0, 0, 0));
        // Destination 5 sits at source position 2.25.
        assert_eq!(t[5], tap(2, 3, 64));
        assert_eq!(t[19], tap(9, 9, 0));
        assert_eq!(taps(1, 3), [tap(0, 0, 0); 3]);
    }

    #[test]
    fn the_axis_words_are_the_taps_flattened() {
        assert_eq!(exact_axis(10, 20)[15..18], [2, 3, 64]);
        assert_eq!(exact_axis(10, 20).len(), 60);
    }

    #[test]
    fn a_blend_of_white_stays_in_sixteen_bits() {
        assert_eq!(blend(255, 255, 0), 65_280);
        assert_eq!(blend(255, 255, 256), 65_280);
    }
}
