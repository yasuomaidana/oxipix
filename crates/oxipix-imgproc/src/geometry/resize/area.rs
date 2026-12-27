//! `INTER_AREA` of 8-bit pictures: every destination pixel is the mean of the source area under it.
//!
//! OpenCV has three algorithms behind the flag, picked by the ratio of the sizes. Whole ratios on both axes sum
//! blocks in integers. Any other shrink weighs the partly covered pixels at the ends of a span in `f32`, along the
//! rows and then down the columns, and rounds once. When an axis grows, both axes blend two source pixels with the
//! 11-bit weights of the generic bilinear code, at positions of their own.

use super::generic::{self, Tap};
use super::simd::{self, OutBuf};
use super::{Picture, Size, average_2x2, for_each_band};
use std::ops::Range;

#[cfg(target_arch = "aarch64")]
mod neon;

/// Resizes `source` into `out` like `cv::resize(..., INTER_AREA)`.
pub(crate) fn resize_into<'a>(source: Picture, out: OutBuf<'a>, target: Size) -> &'a mut [u8] {
    if source.size == target {
        return simd::copy_from_slice(out, source.data);
    }
    let x = scale(source.size.width, target.width);
    let y = scale(source.size.height, target.height);
    if x < 1.0 || y < 1.0 {
        let columns = taps(source.size.width, target.width);
        let rows = taps(source.size.height, target.height);
        generic::resample_into(source, out, &columns, rows)
    } else if x.fract() != 0.0 || y.fract() != 0.0 {
        spans_into(source, out, target)
    } else if (x, y) == (2.0, 2.0) && source.channels != 2 {
        average_2x2(source, out)
    } else {
        blocks_into(source, out, target, (x as usize, y as usize))
    }
}

/// Source pixels per destination pixel, with the rounding of OpenCV (which can miss a whole ratio by one bit, and
/// then takes the path of the fractional ones).
fn scale(source: usize, target: usize) -> f64 {
    1.0 / (target as f64 / source as f64)
}

/// The two source pixels of every destination position when an axis grows. A destination pixel that lies inside
/// one source pixel copies it; one that straddles two blends them by the parts it covers.
fn taps(source: usize, target: usize) -> Vec<Tap> {
    let (scale, inverse) = (scale(source, target), target as f64 / source as f64);
    (0..target)
        .map(|d| {
            let index = (d as f64 * scale).floor();
            let covered = ((d + 1) as f64 - (index + 1.0) * inverse) as f32;
            if covered <= 0.0 || index as usize >= source - 1 {
                Tap::new((index as usize).min(source - 1) as i32, 0.0)
            } else {
                Tap::new(index as i32, covered.fract())
            }
        })
        .collect()
}

/// The nearest whole number of a mean of bytes, halves to even: adding 1.5 * 2^23 leaves it in the low bits of the
/// `f32`, which vectorises on every target. The rounding errors of a long span can carry a mean out of the range of a
/// byte, so it saturates first.
fn round(mean: f32) -> u8 {
    (mean.clamp(0.0, 255.0) + 12_582_912.0).to_bits() as u8
}

/// Averages blocks of `x` by `y` source pixels.
fn blocks_into<'a>(
    source: Picture,
    out: OutBuf<'a>,
    target: Size,
    (x, y): (usize, usize),
) -> &'a mut [u8] {
    let channels = source.channels;
    let row_len = target.width * channels;
    let stride = source.size.width * channels;
    for_each_band(out, row_len, |first, band| {
        let src = &source.data[first * y * stride..][..band.len() / row_len * y * stride];
        let mut blocks = Blocks::new(channels, stride, (x, y));
        #[cfg(target_arch = "aarch64")]
        if (x, y) == (4, 4) && matches!(channels, 1 | 4) {
            return neon::quarter_band(src, stride, channels, band, |lines, done, rest| {
                blocks.average(lines, done, rest)
            });
        }
        band.write_rows(row_len, |k, row| {
            blocks.average(&src[k * y * stride..][..y * stride], 0, row)
        })
    })
}

/// Source rows whose bytes add up in 16 bits.
const ROWS_IN_U16: usize = 257;

/// Averages rows of blocks: the source rows are added first, as many bytes at a time as a vector holds, and then the
/// columns of each block.
struct Blocks {
    channels: usize,
    stride: usize,
    x: usize,
    share: f32,
    columns: Vec<u16>,
    sums: Vec<u64>,
}

impl Blocks {
    fn new(channels: usize, stride: usize, (x, y): (usize, usize)) -> Self {
        Self {
            channels,
            stride,
            x,
            share: 1.0 / (x * y) as f32,
            columns: vec![0; stride],
            sums: vec![0; stride / x],
        }
    }

    /// The bytes of an output row from byte `done` on, from the source rows `lines` of its blocks.
    fn average<'a>(&mut self, lines: &[u8], done: usize, out: OutBuf<'a>) -> &'a mut [u8] {
        let add = [
            add_columns::<1>,
            add_columns::<2>,
            add_columns::<3>,
            add_columns::<4>,
        ][self.channels - 1];
        let sums = &mut self.sums[..out.len()];
        let from = done * self.x;
        sums.fill(0);
        for group in lines.chunks(ROWS_IN_U16 * self.stride) {
            let columns = &mut self.columns[..self.stride - from];
            columns.fill(0);
            for line in group.chunks_exact(self.stride) {
                for (sum, &value) in columns.iter_mut().zip(&line[from..]) {
                    *sum += u16::from(value);
                }
            }
            add(columns, self.x, sums);
        }
        out.fill_chunks::<1>(|i, byte| byte[0] = round(sums[i] as f32 * self.share))
    }
}

/// Adds every run of `x` pixels to the sum of its block.
fn add_columns<const C: usize>(columns: &[u16], x: usize, sums: &mut [u64]) {
    let runs = columns.as_chunks::<C>().0.chunks_exact(x);
    for (sum, run) in sums.as_chunks_mut::<C>().0.iter_mut().zip(runs) {
        for pixel in run {
            for (total, &value) in sum.iter_mut().zip(pixel) {
                *total += u64::from(value);
            }
        }
    }
}

/// The source pixels under every destination pixel of a shrunk axis.
struct Spans {
    /// The first source pixel, and where the weights of the span are in `weights`.
    spans: Vec<(usize, Range<usize>)>,
    weights: Vec<f32>,
}

impl Spans {
    /// The spans of an axis shrunk from `source` to `target` pixels.
    fn new(source: usize, target: usize) -> Self {
        let scale = scale(source, target);
        let mut all = Self {
            spans: Vec::with_capacity(target),
            weights: Vec::with_capacity(source + 2 * target),
        };
        for d in 0..target {
            let begin = d as f64 * scale;
            all.push(begin, begin + scale, source);
        }
        all
    }

    /// Adds the span from `begin` to `end`. OpenCV leaves out a partly covered pixel of less than a thousandth.
    fn push(&mut self, begin: f64, end: f64, source: usize) {
        let length = (end - begin).min(source as f64 - begin);
        let last = (end.floor() as usize).min(source - 1);
        let whole = (begin.ceil() as usize).min(last);
        let (head, tail) = (whole as f64 - begin, end - last as f64);
        let from = self.weights.len();
        let mut first = whole;
        if head > 1e-3 {
            first -= 1;
            self.weights.push((head / length) as f32);
        }
        let inside = std::iter::repeat_n((1.0 / length) as f32, last - whole);
        self.weights.extend(inside);
        if tail > 1e-3 {
            self.weights
                .push((tail.min(1.0).min(length) / length) as f32);
        }
        self.spans.push((first, from..self.weights.len()));
    }

    /// The first source pixel of span `d` and the weights from there on.
    fn get(&self, d: usize) -> (usize, &[f32]) {
        let (first, range) = &self.spans[d];
        (*first, &self.weights[range.clone()])
    }
}

/// Averages spans whose ends cover source pixels partly.
fn spans_into<'a>(source: Picture, out: OutBuf<'a>, target: Size) -> &'a mut [u8] {
    let columns = Columns::new(source.size.width, target.width, source.channels);
    let rows = Spans::new(source.size.height, target.height);
    let row_len = target.width * source.channels;
    let stride = source.size.width * source.channels;
    for_each_band(out, row_len, |first, band| {
        let (mut sums, mut shrunk) = (vec![0f32; row_len], vec![0f32; row_len]);
        // The source row in `shrunk`: the last one of a span is often the first one of the next.
        let mut held = usize::MAX;
        band.write_rows(row_len, |k, row| {
            sums.fill(0.0);
            let (top, weights) = rows.get(first + k);
            for (y, &weight) in (top..).zip(weights) {
                if held != y {
                    columns.shrink(
                        source.channels,
                        &source.data[y * stride..][..stride],
                        &mut shrunk,
                    );
                    held = y;
                }
                for (sum, &value) in sums.iter_mut().zip(&shrunk) {
                    *sum += value * weight;
                }
            }
            row.fill_chunks::<1>(|i, byte| byte[0] = round(sums[i]))
        })
    })
}

/// Destination pixels computed side by side by [`Even`].
const LANES: usize = 4;

/// [`LANES`] spans that follow each other, of `N` source pixels each.
pub(super) struct Group<const N: usize> {
    /// The first source pixel of every span.
    pub(super) firsts: [usize; LANES],
    /// The weights of all their first pixels, all their second ones...
    pub(super) weights: [[f32; LANES]; N],
}

/// Spans of `N` source pixels each, the short ones filled up with weights of zero, which add nothing: a loop without
/// a count of its own per span, and [`LANES`] spans in one vector.
struct Even<const N: usize> {
    groups: Vec<Group<N>>,
    #[cfg(target_arch = "aarch64")]
    picks: Vec<neon::Picks<N>>,
}

impl<const N: usize> Even<N> {
    /// `spans`, none longer than `N`, over an axis of `source >= N` pixels. The last group is filled up with repeats of
    /// the last span.
    fn new(spans: &Spans, source: usize) -> Self {
        let last = spans.spans.len() - 1;
        let group = |g: usize| {
            let (mut firsts, mut weights) = ([0; LANES], [[0.0; LANES]; N]);
            for lane in 0..LANES {
                let (first, own) = spans.get((g * LANES + lane).min(last));
                // A span at the end of the axis is filled up at its beginning.
                let start = first.min(source - N);
                firsts[lane] = start;
                for (slot, &weight) in weights[first - start..].iter_mut().zip(own) {
                    slot[lane] = weight;
                }
            }
            Group { firsts, weights }
        };
        let groups: Vec<_> = (0..=last / LANES).map(group).collect();
        Self {
            #[cfg(target_arch = "aarch64")]
            picks: groups.iter().map(neon::Picks::new).collect(),
            groups,
        }
    }

    /// [`shrink_row`] for these spans of a row of one channel.
    fn shrink(&self, line: &[u8], out: &mut [f32]) {
        #[cfg(target_arch = "aarch64")]
        let done = neon::shrink_groups(line, &self.groups, &self.picks, out);
        #[cfg(not(target_arch = "aarch64"))]
        let done = 0;
        let rest = out[done * LANES..].chunks_mut(LANES);
        for (means, Group { firsts, weights }) in rest.zip(&self.groups[done..]) {
            let runs = firsts.map(|first| line[first..].first_chunk::<N>());
            let runs = runs.map(|run| run.expect("every span is inside the row"));
            let mut sums = [0f32; LANES];
            for (k, weights) in weights.iter().enumerate() {
                let values = runs.map(|run| f32::from(run[k]));
                for lane in 0..LANES {
                    sums[lane] += values[lane] * weights[lane];
                }
            }
            means.copy_from_slice(&sums[..means.len()]);
        }
    }
}

/// The spans of the columns, in the form that suits their length and the number of channels.
enum Columns {
    Two(Even<2>),
    Three(Even<3>),
    Four(Even<4>),
    Any(Spans),
}

impl Columns {
    /// Pixels of several channels fill a vector on their own, so only those of one are computed side by side.
    fn new(source: usize, target: usize, channels: usize) -> Self {
        let spans = Spans::new(source, target);
        let longest = spans.spans.iter().map(|(_, range)| range.len()).max();
        match (channels, longest) {
            (1, Some(2)) => Self::Two(Even::new(&spans, source)),
            (1, Some(3)) => Self::Three(Even::new(&spans, source)),
            (1, Some(4)) => Self::Four(Even::new(&spans, source)),
            _ => Self::Any(spans),
        }
    }

    /// The weighted mean of every span of a source row.
    fn shrink(&self, channels: usize, line: &[u8], out: &mut [f32]) {
        match self {
            Self::Two(spans) => spans.shrink(line, out),
            Self::Three(spans) => spans.shrink(line, out),
            Self::Four(spans) => spans.shrink(line, out),
            Self::Any(spans) => {
                let any = [
                    shrink_row::<1>,
                    shrink_row::<2>,
                    shrink_row::<3>,
                    shrink_row::<4>,
                ];
                any[channels - 1](line, spans, out)
            }
        }
    }
}

/// The weighted mean of every span of a source row, of any length.
fn shrink_row<const C: usize>(line: &[u8], columns: &Spans, out: &mut [f32]) {
    let pixels = line.as_chunks::<C>().0;
    for (d, mean) in out.as_chunks_mut::<C>().0.iter_mut().enumerate() {
        let (first, weights) = columns.get(d);
        // Not summed in `out`, where every addition would wait for the one before to reach the memory.
        let mut sums = [0f32; C];
        for (pixel, &weight) in pixels[first..].iter().zip(weights) {
            for (sum, &value) in sums.iter_mut().zip(pixel) {
                *sum += f32::from(value) * weight;
            }
        }
        *mean = sums;
    }
}

#[cfg(test)]
mod tests {
    use super::super::{resize_area, resize_area_into};
    use super::*;
    use crate::testing::noise;
    use image::{GrayImage, Luma, RgbaImage};
    use rstest::rstest;

    #[rstest]
    #[case(0.0, 0)]
    #[case(0.5, 0)]
    #[case(1.5, 2)]
    #[case(2.5, 2)]
    #[case(254.49, 254)]
    #[case(255.4, 255)]
    #[case(255.6, 255)]
    #[case(300.0, 255)]
    #[case(-0.6, 0)]
    fn means_round_to_the_nearest_with_halves_to_even(#[case] mean: f32, #[case] want: u8) {
        assert_eq!(round(mean), want);
    }

    #[rstest]
    #[case::fractional(5, 2, [vec![0.4, 0.4, 0.2], vec![0.2, 0.4, 0.4]])]
    #[case::whole_but_for_one_bit(98, 2, [vec![1.0 / 49.0; 49], vec![1.0 / 49.0; 49]])]
    fn spans_weigh_the_pixels_they_cover(
        #[case] source: usize,
        #[case] target: usize,
        #[case] want: [Vec<f32>; 2],
    ) {
        let spans = Spans::new(source, target);
        for (d, want) in want.iter().enumerate() {
            let (first, got) = spans.get(d);
            assert_eq!((first, got.len()), (d * source / 2, want.len()));
            let close = |(a, b): (&f32, &f32)| (a - b).abs() < 1e-6;
            assert!(got.iter().zip(want).all(close), "{got:?}");
        }
    }

    /// Every span is inside the axis, starts where the previous one ends and has weights that add up to one.
    #[test]
    fn spans_cover_the_axis_in_order() {
        for (source, target) in (1..90).flat_map(|s| (1..=s).map(move |t| (s, t))) {
            let spans = Spans::new(source, target);
            let mut end = 0;
            for d in 0..target {
                let (first, weights) = spans.get(d);
                assert!(first == end || first + 1 == end, "{source} -> {target}");
                assert!((weights.iter().sum::<f32>() - 1.0).abs() < 1e-3);
                end = first + weights.len();
            }
            assert_eq!(end, source, "{source} -> {target}");
        }
    }

    #[test]
    fn an_enlarged_pixel_blends_only_where_it_straddles_two() {
        // Three pixels over two: the middle one covers half of each.
        let image = GrayImage::from_raw(2, 1, vec![0, 200]).expect("two pixels");
        assert_eq!(resize_area(&image, 3, 1).into_raw(), [0, 100, 200]);
        assert_eq!(
            resize_area(&image, 4, 2).into_raw(),
            [0, 0, 200, 200].repeat(2)
        );
    }

    /// The `f32` weights of a span of hundreds of thousands of pixels add up to more than one.
    #[rstest]
    #[case::along_a_row((349_945, 1), (2, 1))]
    #[case::down_a_column((1, 349_945), (1, 2))]
    #[case::both_axes((349_945, 3), (2, 2))]
    #[case::three_spans((599_999, 1), (3, 1))]
    #[case::five_spans((1_199_993, 1), (5, 1))]
    fn a_long_span_of_white_stays_white(#[case] source: (u32, u32), #[case] target: (u32, u32)) {
        let white = GrayImage::from_pixel(source.0, source.1, Luma([255]));
        let out = resize_area(&white, target.0, target.1).into_raw();
        assert!(out.iter().all(|v| *v == 255), "{out:?}");
    }

    /// Every sum of 16 bytes, in rows of 37 blocks: the vectors take most of a row and the scalar code its end.
    #[rstest]
    #[case::grey(1)]
    #[case::two_channels(2)]
    #[case::four_channels(4)]
    fn every_sum_of_a_4x4_block_rounds_halves_to_even(#[case] channels: usize) {
        let (width, height) = (37, 111);
        let sum = |x: usize, y: usize, c: usize| (y * width + x + 1021 * c) % 4081;
        let mut data = Vec::new();
        for i in 0..16 * width * height * channels {
            let (c, x, y) = (
                i % channels,
                i / channels % (4 * width),
                i / channels / (4 * width),
            );
            let (sum, place) = (sum(x / 4, y / 4, c), (x % 4 * 5 + y % 4 * 7) % 16);
            data.push((sum / 16 + usize::from(place < sum % 16)) as u8);
        }
        let source = Picture {
            data: &data,
            size: Size {
                width: 4 * width,
                height: 4 * height,
            },
            channels,
        };
        let mut out = vec![0; width * height * channels];
        simd::write_into(&mut out, |buf| {
            blocks_into(source, buf, Size { width, height }, (4, 4))
        });
        for (i, &byte) in out.iter().enumerate() {
            let sum = sum(i / channels % width, i / channels / width, i % channels);
            assert_eq!(
                f64::from(byte),
                (sum as f64 / 16.0).round_ties_even(),
                "{sum}"
            );
        }
    }

    /// Spans computed side by side add up in the same order as one at a time, so no bit differs.
    #[test]
    fn spans_side_by_side_equal_spans_one_by_one() {
        let line = noise(90, 1, 9).into_raw();
        for (source, target) in (2..90).flat_map(|s| (1..s).map(move |t| (s, t))) {
            let (mut fast, mut slow) = (vec![1.0; target], vec![2.0; target]);
            Columns::new(source, target, 1).shrink(1, &line[..source], &mut fast);
            shrink_row::<1>(&line[..source], &Spans::new(source, target), &mut slow);
            assert_eq!(fast, slow, "{source} -> {target}");
        }
    }

    #[test]
    fn a_block_sum_past_32_bits_is_still_the_mean() {
        let white = GrayImage::from_pixel(4200, 4200, Luma([255]));
        assert_eq!(resize_area(&white, 1, 1).into_raw(), [255]);
    }

    #[test]
    fn every_pixel_of_an_existing_picture_is_overwritten() {
        let image = noise(60, 40, 6);
        for (width, height) in [(20, 10), (37, 23), (75, 13), (60, 40)] {
            let mut out = GrayImage::from_pixel(width, height, Luma([77]));
            resize_area_into(&image, &mut out);
            assert_eq!(out, resize_area(&image, width, height));
        }
    }

    /// The channels do not mix: every plane of a picture resizes as it does alone.
    #[rstest]
    #[case::whole(20, 10)]
    #[case::halved(30, 20)]
    #[case::fractional(37, 23)]
    #[case::one_axis_grows(75, 13)]
    #[case::same(60, 40)]
    fn every_channel_equals_its_own_grey_picture(#[case] width: u32, #[case] height: u32) {
        let planes = [1, 2, 3, 4].map(|seed| noise(60, 40, seed));
        let data = (0..60 * 40).flat_map(|i| planes.each_ref().map(|p| p.as_raw()[i]));
        let image = RgbaImage::from_raw(60, 40, data.collect()).expect("four planes");
        let out = resize_area(&image, width, height);
        for (c, plane) in planes.iter().enumerate() {
            let alone = resize_area(plane, width, height);
            let channel = out.iter().skip(c).step_by(4);
            assert!(alone.iter().eq(channel), "channel {c}");
        }
    }
}
