//! OpenCV's generic bilinear resize of 8-bit pictures (the `Portable` mode): `f32` positions, 11-bit weights
//! and a horizontal pass kept at 11 fractional bits, before the vertical blend.
//!
//! The horizontal pass stores `h >> 4` (the vertical blend only reads that), which fits in 16 bits, so both
//! passes work on 16-bit values.

use super::for_each_band;
use super::simd::{self, OutBuf};
use super::{Picture, RowCache, Size};
use std::ops::Range;

/// Weight resolution: 1 << 11 is one.
const SCALE: f32 = 2048.0;

/// Source pixels and the two weights of one destination column or row.
#[derive(Clone, Copy)]
pub(crate) struct Tap {
    /// Index of the first source (unclamped for rows: may be -1 or `size`).
    index: i32,
    first: i32,
    second: i32,
}

impl Tap {
    /// The tap of source pixels `index` and `index + 1`, `fraction` of the way from the first to the second.
    pub(crate) fn new(index: i32, fraction: f32) -> Self {
        Self {
            index,
            first: ((1.0 - fraction) * SCALE).round_ties_even() as i32,
            second: (fraction * SCALE).round_ties_even() as i32,
        }
    }
}

/// The taps of an axis resized from `source` to `target` pixels. `edge` clamps positions to the picture
/// (columns); rows keep their out-of-range index and are clamped when read.
pub(crate) fn taps(source: usize, target: usize, edge: bool) -> Vec<Tap> {
    let scale = 1.0 / (target as f64 / source as f64);
    (0..target)
        .map(|x| {
            let position = ((x as f64 + 0.5) * scale - 0.5) as f32;
            let mut index = position.floor() as i32;
            let mut fraction = position - index as f32;
            if edge && index < 0 {
                (index, fraction) = (0, 0.0);
            }
            if edge && index >= source as i32 - 1 {
                (index, fraction) = (source as i32 - 1, 0.0);
            }
            Tap::new(index, fraction)
        })
        .collect()
}

/// The taps of an axis as `[index, first weight, second weight]` words (the index may be -1 for rows), for the
/// GPU kernel. `columns` clamps the positions to the picture as the generic resize does for columns.
#[must_use]
pub fn portable_axis(source: usize, target: usize, columns: bool) -> Vec<u32> {
    taps(source, target, columns)
        .iter()
        .flat_map(|t| [t.index as u32, t.first as u32, t.second as u32])
        .collect()
}

/// The columns of a resize as parallel arrays, the layout the vector code reads.
pub(crate) struct Columns {
    /// The left source pixel of each destination pixel.
    pub(crate) index: Vec<u32>,
    /// The right source pixel (the left one plus one, kept inside the picture).
    pub(crate) right: Vec<u32>,
    /// The two weights packed as `first | second << 16` (each at most 2048).
    pub(crate) pair: Vec<u32>,
    /// The table-lookup windows of the leading blocks of the row (empty off aarch64 or until [`Self::windowed`]).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) windows: Vec<Window>,
    /// The source bytes the windows were made for: the vector code reads up to this many.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) window_line: usize,
}

/// Output elements of a [`Window`] step, and the source bytes its table reads.
pub(crate) const STEP: usize = 16;
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) const REACH: usize = 64;

/// Sixteen consecutive output elements whose sources lie in 64 consecutive source bytes, so the vector code
/// can pick them with two table lookups. Three-channel rows use 15 of the 16 lanes (the step is 15), so that
/// a step is a whole number of pixels no more than for the other channel counts.
#[derive(Clone, Copy)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) struct Window {
    /// The first source byte of the window.
    pub(crate) base: u32,
    /// Byte indices into the window of the left and the right source of each output element.
    pub(crate) left: [u8; STEP],
    pub(crate) right: [u8; STEP],
    /// The weights of the two sources (at most 2048 each).
    pub(crate) first: [u16; STEP],
    pub(crate) second: [u16; STEP],
}

impl Columns {
    /// The columns of `taps` (made with `edge`) over a source row of `width` pixels.
    pub(crate) fn new(taps: &[Tap], width: usize) -> Self {
        let last = width as u32 - 1;
        Self {
            index: taps.iter().map(|t| t.index as u32).collect(),
            right: taps
                .iter()
                .map(|t| (t.index as u32 + 1).min(last))
                .collect(),
            pair: taps
                .iter()
                .map(|t| t.first as u32 | (t.second as u32) << 16)
                .collect(),
            windows: Vec::new(),
            window_line: 0,
        }
    }

    /// The elements one [`Window`] step advances over a row of `channels`-channel pixels.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) fn advance(channels: usize) -> usize {
        if channels == 3 { STEP - 1 } else { STEP }
    }

    /// These columns without [`Window`]s: only aarch64 has code that reads them.
    #[cfg(not(target_arch = "aarch64"))]
    pub(crate) fn windowed(self, _: usize, _: usize) -> Self {
        self
    }

    /// These columns with the [`Window`]s of the leading blocks of a row of `line_len` source bytes that fit
    /// them and `channels`-channel output rows.
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn windowed(mut self, channels: usize, line_len: usize) -> Self {
        self.window_line = line_len;
        let step = Self::advance(channels);
        let out_len = self.index.len() * channels;
        let mut start = 0;
        while start + STEP <= out_len {
            match self.window(channels, start, step, line_len) {
                Some(window) => self.windows.push(window),
                None => break,
            }
            start += step;
        }
        self
    }

    #[cfg(target_arch = "aarch64")]
    /// The window of the output elements `start..start + STEP`, or `None` if its sources do not fit one.
    fn window(
        &self,
        channels: usize,
        start: usize,
        step: usize,
        line_len: usize,
    ) -> Option<Window> {
        let element = |j: usize| {
            let e = start + j.min(step - 1);
            let (p, c) = (e / channels, e % channels);
            let at = |x: u32| x as usize * channels + c;
            let pair = self.pair[p];
            (
                at(self.index[p]),
                at(self.right[p]),
                (pair & 0xFFFF) as u16,
                (pair >> 16) as u16,
            )
        };
        let all: Vec<_> = (0..STEP).map(element).collect();
        let low = all.iter().map(|e| e.0.min(e.1)).min()?;
        let top = all.iter().map(|e| e.0.max(e.1)).max()?;
        // The window may start before its first source, so that the last ones of a row still have 64 bytes.
        let base = low.min(line_len.checked_sub(REACH)?);
        if top - base >= REACH {
            return None;
        }
        let mut window = Window {
            base: base as u32,
            left: [0; STEP],
            right: [0; STEP],
            first: [0; STEP],
            second: [0; STEP],
        };
        for (j, (l, r, f, s)) in all.into_iter().enumerate() {
            (window.left[j], window.right[j]) = ((l - base) as u8, (r - base) as u8);
            (window.first[j], window.second[j]) = (f, s);
        }
        Some(window)
    }

    /// Source pixels needed by the vector code: one past the rightmost one read.
    pub(crate) fn reach(&self) -> usize {
        self.right.last().map_or(0, |r| *r as usize + 1)
    }
}

/// What a generic resize of one size needs besides the pixels: the columns and the taps of the rows.
pub(crate) struct Setup {
    columns: Columns,
    rows: Vec<Tap>,
}

impl Setup {
    /// The setup of a resize of `channels`-channel pictures from `s` to `d`.
    pub(crate) fn new(channels: usize, s: Size, d: Size) -> Self {
        let columns = taps(s.width, d.width, true);
        Self::of(channels, s.width, &columns, taps(s.height, d.height, false))
    }

    /// The setup for `channels`-channel pictures of `width` pixels from the taps of the destination columns, which stay
    /// inside the picture, and rows.
    fn of(channels: usize, width: usize, columns: &[Tap], rows: Vec<Tap>) -> Self {
        Self {
            columns: Columns::new(columns, width).windowed(channels, width * channels),
            rows,
        }
    }
}

/// Resizes `source` into `out` with OpenCV's generic code.
pub(crate) fn resize_into<'a>(source: Picture, out: OutBuf<'a>, target: Size) -> &'a mut [u8] {
    let setup = super::cache::generic(source.channels, source.size, target);
    // Exact doubling has fixed weights (a quarter and three quarters), so no gathering is needed.
    let doubling = target.width == 2 * source.size.width && source.channels > 2;
    resample_with(source, out, &setup, doubling)
}

/// Resamples `source` into `out` at the taps of the destination columns, which stay inside the picture, and rows.
pub(crate) fn resample_into<'a>(
    source: Picture,
    out: OutBuf<'a>,
    columns: &[Tap],
    rows: Vec<Tap>,
) -> &'a mut [u8] {
    let setup = Setup::of(source.channels, source.size.width, columns, rows);
    resample_with(source, out, &setup, false)
}

/// Resamples `source` into `out`; `doubling` says that the columns are those of an exact doubling by [`taps`], of 3 or 4
/// channels.
fn resample_with<'a>(
    source: Picture,
    out: OutBuf<'a>,
    setup: &Setup,
    doubling: bool,
) -> &'a mut [u8] {
    let (columns, rows) = (&setup.columns, &setup.rows);
    let (channels, row_len) = (source.channels, columns.index.len() * source.channels);
    let stride = source.size.width * channels;
    let last = source.size.height as i32 - 1;
    for_each_band(out, row_len, |first, band| {
        let mut cache = RowCache::<i16>::new(row_len);
        band.write_rows(row_len, |k, row| {
            let tap = rows[first + k];
            let at = |r: i32| r.clamp(0, last) as usize;
            let fill = |index: usize, buffer: &mut [i16]| {
                let line = &source.data[index * stride..][..stride];
                simd::resample(line, columns, (channels, doubling), buffer);
            };
            let (top, bottom) = cache.pair(at(tap.index), at(tap.index + 1), fill);
            simd::blend_generic(top, bottom, (tap.first, tap.second), row)
        })
    })
}

/// The scalar definition of [`simd::horizontal`]: one source row resampled to `columns.len()` pixels,
/// `(left * w0 + right * w1) >> 4` per channel, from destination pixel `from` on.
pub(crate) fn horizontal_scalar(
    line: &[u8],
    columns: &Columns,
    from: usize,
    channels: usize,
    out: &mut [i16],
) {
    type Resample = fn(&[u8], &Columns, usize, &mut [i16]);
    const BY_CHANNELS: [Resample; 4] = [
        horizontal_from::<1>,
        horizontal_from::<2>,
        horizontal_from::<3>,
        horizontal_from::<4>,
    ];
    BY_CHANNELS[channels.clamp(1, 4) - 1](line, columns, from, out);
}

fn horizontal_from<const C: usize>(line: &[u8], columns: &Columns, from: usize, out: &mut [i16]) {
    let pixels = line.as_chunks::<C>().0;
    let outs = out.as_chunks_mut::<C>().0;
    for (i, o) in outs.iter_mut().enumerate().skip(from) {
        let (left, right) = (
            pixels[columns.index[i] as usize],
            pixels[columns.right[i] as usize],
        );
        let (first, second) = (columns.pair[i] & 0xFFFF, columns.pair[i] >> 16);
        for c in 0..C {
            let sum = i32::from(left[c]) * first as i32 + i32::from(right[c]) * second as i32;
            o[c] = (sum >> 4) as i16;
        }
    }
}

/// The scalar definition of [`simd::horizontal_double`]: the source pixels `pixels` of a row doubled in width.
///
/// Destination pixels `2 * p` and `2 * p + 1` sit a quarter pixel left and right of source pixel `p`, so
/// their weights are always 512 and 1536 (of 2048): `(512 * a + 1536 * b) >> 4` is `32 * a + 96 * b`, with the
/// edge pixels repeated.
#[cfg_attr(not(any(test, target_arch = "x86_64")), allow(dead_code))]
pub(crate) fn double_scalar(line: &[u8], channels: usize, pixels: Range<usize>, out: &mut [i16]) {
    let last = line.len() / channels - 1;
    for p in pixels {
        for c in 0..channels {
            let at = |q: usize| i16::from(line[q.min(last) * channels + c]);
            let (left, mid, right) = (at(p.saturating_sub(1)), at(p), at(p + 1));
            out[2 * p * channels + c] = 32 * left + 96 * mid;
            out[(2 * p + 1) * channels + c] = 96 * mid + 32 * right;
        }
    }
}

/// The scalar definition of [`simd::blend_generic`]:
/// `(((b0 * top) >> 16) + ((b1 * bottom) >> 16) + 2) >> 2`, saturated to 8 bits.
pub(crate) fn blend_scalar<'a>(
    top: &[i16],
    bottom: &[i16],
    (b0, b1): (i32, i32),
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    let (top, bottom) = (&top[..out.len()], &bottom[..out.len()]);
    out.fill_chunks::<1>(|i, o| {
        let sum = ((b0 * i32::from(top[i])) >> 16) + ((b1 * i32::from(bottom[i])) >> 16);
        o[0] = ((sum + 2) >> 2).clamp(0, 255) as u8;
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type Blend = for<'a> fn(&[i16], &[i16], (i32, i32), OutBuf<'a>) -> &'a mut [u8];

    #[test]
    fn a_window_step_is_a_whole_number_of_pixels() {
        assert_eq!(
            [1, 2, 3, 4].map(Columns::advance),
            [STEP, STEP, STEP - 1, STEP]
        );
    }

    #[test]
    fn the_gpu_axis_words_are_the_taps_flattened() {
        assert_eq!(portable_axis(10, 20, true)[15..18], [2, 1536, 512]);
        assert_eq!(portable_axis(10, 20, false)[..3], [u32::MAX, 512, 1536]);
        assert_eq!(portable_axis(10, 20, false).len(), 60);
    }

    #[test]
    fn column_taps_clamp_at_both_ends() {
        let t = taps(10, 20, true);
        assert_eq!((t[0].index, t[0].first, t[0].second), (0, 2048, 0));
        assert_eq!((t[19].index, t[19].first, t[19].second), (9, 2048, 0));
        // Destination 5 sits at source position 2.25: weights 0.75 and 0.25.
        assert_eq!((t[5].index, t[5].first, t[5].second), (2, 1536, 512));
    }

    #[test]
    fn row_taps_keep_their_out_of_range_index() {
        let t = taps(10, 20, false);
        assert_eq!((t[0].index, t[0].first, t[0].second), (-1, 512, 1536));
        assert_eq!(t[19].index, 9);
        assert_eq!(t[19].first + t[19].second, 2048);
    }

    #[test]
    fn the_generic_blend_matches_between_scalar_and_vector_code() {
        let rows = |len: usize, step: usize| -> Vec<i16> {
            (0..len).map(|i| (i * step % 32641) as i16).collect()
        };
        for len in (0..70).chain([777]) {
            let (top, bottom) = (rows(len, 4999), rows(len, 7919));
            let blend = |f: Blend, weights| simd::filled(len, |buf| f(&top, &bottom, weights, buf));
            for weights in [(2048, 0), (0, 2048), (1024, 1024), (700, 1348), (1, 2047)] {
                assert_eq!(
                    blend(simd::blend_generic, weights),
                    blend(blend_scalar, weights),
                    "{len} {weights:?}"
                );
            }
        }
    }

    #[test]
    fn the_vector_resampling_matches_the_scalar_one() {
        for channels in 1..=4usize {
            for (width, target) in [
                (1, 1),
                (2, 5),
                (9, 4),
                (33, 29),
                (200, 167),
                (640, 533),
                (97, 300),
                (1000, 333),
                (1000, 100),
                (70, 3),
                (1000, 1000),
                (4000, 1999),
            ] {
                let columns = Columns::new(&taps(width, target, true), width)
                    .windowed(channels, width * channels);
                let line = crate::testing::noise((width * channels) as u32, 1, 3).into_raw();
                let (mut fast, mut slow) = (vec![0; target * channels], vec![7; target * channels]);
                simd::horizontal(&line, &columns, channels, &mut fast);
                horizontal_scalar(&line, &columns, 0, channels, &mut slow);
                assert_eq!(fast, slow, "{channels} channels {width} -> {target}");
            }
        }
    }

    #[test]
    fn the_doubling_resampling_matches_the_generic_one() {
        for channels in 3..=4usize {
            for width in (1..70).chain([97, 640, 1921]) {
                let target = 2 * width;
                let columns = Columns::new(&taps(width, target, true), width);
                let line = crate::testing::noise((width * channels) as u32, 1, 5).into_raw();
                let (mut fast, mut slow) = (vec![9; target * channels], vec![7; target * channels]);
                simd::horizontal_double(&line, channels, &mut fast);
                horizontal_scalar(&line, &columns, 0, channels, &mut slow);
                assert_eq!(fast, slow, "{channels} channels width {width}");
                let mut plain = vec![5; target * channels];
                double_scalar(&line, channels, 0..width, &mut plain);
                assert_eq!(plain, slow, "{channels} channels width {width}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "three or four channels")]
    fn doubling_refuses_other_channel_counts() {
        simd::horizontal_double(&[0; 4], 2, &mut [0; 8]);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn a_short_row_is_refused() {
        let columns = Columns::new(&taps(8, 8, true), 8);
        simd::horizontal(&[0; 7], &columns, 1, &mut [0; 8]);
    }

    #[test]
    fn a_full_scale_blend_saturates_to_white() {
        let out = simd::filled(1, |buf| blend_scalar(&[32640], &[32640], (2048, 2048), buf));
        assert_eq!(out, [255]);
    }
}
