//! Median filter on 8-bit images with a square window.
//!
//! Windows of 3x3 and 5x5 work on the interleaved bytes: the neighbours of a byte are `channels` bytes apart,
//! so no plane is split off. For each output row every column of 3 or 5 pixels is sorted once, and shared by
//! the 3 or 5 windows that hold it. A comparison network over the sorted columns then places the median of 16
//! neighbouring bytes at a time, with byte-wise vector `min` / `max` (NEON, SSE2). Rows run in bands on the
//! worker threads (`parallel`). Larger windows fall back to selecting the middle value of each window. Pixels
//! outside the picture repeat the nearest edge pixel.

use crate::bands::{OutBuf, filled, for_each_band};
use image::{ImageBuffer, Pixel};
use wide::u8x16;

/// Bytes a network step handles at once.
const LANES: usize = 16;

/// Output bytes from which the rows are split into bands.
const PARALLEL_FROM: usize = 1 << 14;

type Lane = u8x16;

/// `values[a] = min(values[a], values[b])` and `values[b] = max(..)` for every lane, with literal indices so
/// the lanes stay in vector registers.
#[inline(always)]
fn exchange<const N: usize>(values: &mut [Lane; N], a: usize, b: usize) {
    let (x, y) = (values[a], values[b]);
    values[a] = x.min(y);
    values[b] = x.max(y);
}

/// Sorts a column of three pixels, smallest first.
#[inline(always)]
fn sort3(values: &mut [Lane; 3]) {
    column3!(values, exchange);
}

/// Sorts a column of five pixels, smallest first.
#[inline(always)]
fn sort5(values: &mut [Lane; 5]) {
    column5!(values, exchange);
}

/// The median of a 3x3 window given as three ascending columns, `values[3 * column + rank]`.
#[inline(always)]
fn median_of_columns3(values: &mut [Lane; 9]) -> Lane {
    median9_of_columns!(values, exchange)
}

/// The median of a 5x5 window given as five ascending columns, `values[5 * column + rank]`.
#[inline(always)]
fn median_of_columns5(values: &mut [Lane; 25]) -> Lane {
    median25_of_columns!(values, exchange)
}

/// `[f(0), f(1), ...]` written out: around vector loads the compiler does not unroll `array::from_fn`, and builds
/// the lanes in a loop through the stack.
macro_rules! listed {
    ($f:ident; $($i:literal)*) => {
        [$($f($i)),*]
    };
}

/// The two vector steps of a window of side `SIDE`. A trait, so that both are inlined into the row loop.
trait Window<const SIDE: usize> {
    /// The lane group at `start` of the rows of `source`, each column sorted.
    fn columns(source: [&[u8]; SIDE], start: usize) -> [Lane; SIDE];

    /// The medians of the lane group at the start of `lines`, one line of sorted columns per rank.
    fn median(lines: [&[u8]; SIDE], channels: usize) -> Lane;
}

/// The 3x3 window.
struct Three;

impl Window<3> for Three {
    #[inline(always)]
    fn columns(source: [&[u8]; 3], start: usize) -> [Lane; 3] {
        let at = |k: usize| load(source[k], start);
        let mut values = listed!(at; 0 1 2);
        sort3(&mut values);
        values
    }

    #[inline(always)]
    fn median(lines: [&[u8]; 3], channels: usize) -> Lane {
        let at = |i: usize| load(lines[i % 3], i / 3 * channels);
        median_of_columns3(&mut listed!(at; 0 1 2 3 4 5 6 7 8))
    }
}

/// The 5x5 window.
struct Five;

impl Window<5> for Five {
    #[inline(always)]
    fn columns(source: [&[u8]; 5], start: usize) -> [Lane; 5] {
        let at = |k: usize| load(source[k], start);
        let mut values = listed!(at; 0 1 2 3 4);
        sort5(&mut values);
        values
    }

    #[inline(always)]
    fn median(lines: [&[u8]; 5], channels: usize) -> Lane {
        let at = |i: usize| load(lines[i % 5], i / 5 * channels);
        median_of_columns5(&mut listed!(at;
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24))
    }
}

/// The picture and the window of one call, in bytes.
#[derive(Clone, Copy)]
struct Rows<'a> {
    data: &'a [u8],
    row_len: usize,
    height: usize,
    channels: usize,
}

impl<'a> Rows<'a> {
    /// Row `y + k - radius`, clamped to the picture.
    fn window(self, y: usize, k: usize, radius: usize) -> &'a [u8] {
        let row = (y + k).saturating_sub(radius).min(self.height - 1);
        &self.data[row * self.row_len..][..self.row_len]
    }
}

/// Starts of the lane groups that cover `len >= LANES` bytes; the last one overlaps the one before it.
#[inline(always)]
fn groups(len: usize) -> impl Iterator<Item = usize> {
    (0..len.div_ceil(LANES)).map(move |i| (i * LANES).min(len - LANES))
}

#[inline(always)]
fn load(row: &[u8], at: usize) -> Lane {
    let bytes: [u8; LANES] = *row[at..].first_chunk().expect("a whole lane group");
    u8x16::from(bytes)
}

/// Sorts every column of the `SIDE` rows around `y` into `sorted`, one line per rank, each line widened by
/// `radius` copies of its edge pixels on both sides.
#[inline(always)]
fn sort_columns<W: Window<SIDE>, const SIDE: usize>(
    rows: Rows<'_>,
    y: usize,
    sorted: &mut [Vec<u8>; SIDE],
) {
    let (radius, channels) = (SIDE / 2, rows.channels);
    let pad = radius * channels;
    let source: [&[u8]; SIDE] = std::array::from_fn(|k| rows.window(y, k, radius));
    for start in groups(rows.row_len) {
        let values = W::columns(source, start);
        for (line, value) in sorted.iter_mut().zip(&values) {
            line[pad + start..][..LANES].copy_from_slice(&value.to_array());
        }
    }
    for line in sorted {
        let end = pad + rows.row_len;
        for i in 0..pad {
            line[pad - 1 - i] = line[pad - 1 - i + channels];
            line[end + i] = line[end + i - channels];
        }
    }
}

/// Filters the rows from `first` into `band`; `SIDE` is the window side.
#[inline(always)]
fn filter_band<'a, W: Window<SIDE>, const SIDE: usize, const CN: usize>(
    rows: Rows<'_>,
    first: usize,
    band: OutBuf<'a>,
) -> &'a mut [u8] {
    let len = rows.row_len;
    let mut sorted: [Vec<u8>; SIDE] = std::array::from_fn(|_| vec![0; len + (SIDE - 1) * CN]);
    let mut out = vec![0u8; len];
    // A constant, like the offsets of the loads, so that they need no bounds checks.
    let span = LANES + (SIDE - 1) * CN;
    band.write_rows(len, |k, row| {
        sort_columns::<W, SIDE>(rows, first + k, &mut sorted);
        for start in groups(len) {
            // One slice check per line: the lane groups of the `SIDE` columns lie inside this part of it.
            let parts: [&[u8]; SIDE] = std::array::from_fn(|rank| &sorted[rank][start..][..span]);
            out[start..][..LANES].copy_from_slice(&W::median(parts, CN).to_array());
        }
        row.zip_from(&out, &out, |value, _| value)
    })
}

/// One function per window and channel count.
type Band = for<'a> fn(Rows<'_>, usize, OutBuf<'a>) -> &'a mut [u8];

fn band3<'a, const CN: usize>(rows: Rows<'_>, first: usize, band: OutBuf<'a>) -> &'a mut [u8] {
    filter_band::<Three, 3, CN>(rows, first, band)
}

fn band5<'a, const CN: usize>(rows: Rows<'_>, first: usize, band: OutBuf<'a>) -> &'a mut [u8] {
    filter_band::<Five, 5, CN>(rows, first, band)
}

/// The band function for `radius` 1 or 2 and the 1 to 4 channels of an `image` pixel.
fn band_for(radius: usize, channels: usize) -> Band {
    let bands: [Band; 4] = if radius == 1 {
        [band3::<1>, band3::<2>, band3::<3>, band3::<4>]
    } else {
        [band5::<1>, band5::<2>, band5::<3>, band5::<4>]
    };
    bands[channels - 1]
}

/// Median with the column networks, `radius` 1 or 2, for rows of at least [`LANES`] bytes.
fn network_rows(rows: Rows<'_>, radius: usize) -> Vec<u8> {
    let band = band_for(radius, rows.channels);
    filled(rows.data.len(), |out| {
        for_each_band(PARALLEL_FROM, out, rows.row_len, |first, part| {
            band(rows, first, part)
        })
    })
}

/// [`network_rows`] for any width: a picture with rows shorter than a lane group is widened with copies of
/// its last column, which leaves the medians of the real columns unchanged, and cropped again.
fn network_median(
    data: &[u8],
    width: usize,
    height: usize,
    channels: usize,
    radius: usize,
) -> Vec<u8> {
    let row_len = width * channels;
    let wide = LANES.div_ceil(channels) * channels;
    if row_len >= wide {
        let rows = Rows {
            data,
            row_len,
            height,
            channels,
        };
        return network_rows(rows, radius);
    }
    let widened: Vec<u8> = data
        .chunks_exact(row_len)
        .flat_map(|row| {
            let edge = row[row_len - channels..].iter().copied().cycle();
            row.iter().copied().chain(edge).take(wide)
        })
        .collect();
    let rows = Rows {
        data: &widened,
        row_len: wide,
        height,
        channels,
    };
    network_rows(rows, radius)
        .chunks_exact(wide)
        .flat_map(|row| &row[..row_len])
        .copied()
        .collect()
}

/// The image plane copied with `radius` rows and columns of repeated edge pixels on every side.
fn pad(plane: &[u8], size: (usize, usize), radius: usize) -> Vec<u8> {
    let (width, height) = size;
    let mut out = Vec::with_capacity((width + 2 * radius) * (height + 2 * radius));
    for y in 0..height + 2 * radius {
        let row = &plane[y.saturating_sub(radius).min(height - 1) * width..][..width];
        out.extend(std::iter::repeat_n(row[0], radius));
        out.extend_from_slice(row);
        out.extend(std::iter::repeat_n(row[width - 1], radius));
    }
    out
}

/// Median of one plane by selecting the middle value of each window (any radius).
fn select_plane(padded: &[u8], size: (usize, usize), radius: usize) -> Vec<u8> {
    let (width, height) = size;
    let stride = width + 2 * radius;
    let side = 2 * radius + 1;
    let mut window = vec![0u8; side * side];
    let mut out = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            for (dy, row) in window.chunks_exact_mut(side).enumerate() {
                row.copy_from_slice(&padded[(y + dy) * stride + x..][..side]);
            }
            out.push(*window.select_nth_unstable(side * side / 2).1);
        }
    }
    out
}

/// Median filter over the `(2 * radius + 1)` square window, applied to every channel on its own.
#[must_use]
pub fn median_blur<P>(image: &ImageBuffer<P, Vec<u8>>, radius: u32) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (w, h) = image.dimensions();
    if radius == 0 || w == 0 || h == 0 {
        return image.clone();
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let (width, height, r) = (w as usize, h as usize, radius as usize);
    let data = &image.as_raw()[..width * height * channels];
    let out = match r {
        1 | 2 => network_median(data, width, height, channels, r),
        _ => select_channels(data, (width, height), channels, r),
    };
    ImageBuffer::from_raw(w, h, out).expect("same length as the input buffer")
}

/// [`select_plane`] on every channel of an interleaved picture.
fn select_channels(data: &[u8], size: (usize, usize), channels: usize, radius: usize) -> Vec<u8> {
    let mut out = vec![0u8; data.len()];
    for c in 0..channels {
        let plane: Vec<u8> = data.iter().skip(c).step_by(channels).copied().collect();
        let filtered = select_plane(&pad(&plane, size, radius), size, radius);
        for (slot, value) in out.iter_mut().skip(c).step_by(channels).zip(filtered) {
            *slot = value;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise as seeded;
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use rstest::rstest;

    fn noise(w: u32, h: u32) -> GrayImage {
        seeded(w, h, 0xC0FF_EE11)
    }

    /// Sorted window with replicated edges.
    fn naive(image: &GrayImage, radius: i64) -> GrayImage {
        let (w, h) = (i64::from(image.width()), i64::from(image.height()));
        GrayImage::from_fn(image.width(), image.height(), |x, y| {
            let mut window: Vec<u8> = (-radius..=radius)
                .flat_map(|dy| (-radius..=radius).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| {
                    let (u, v) = (
                        (i64::from(x) + dx).clamp(0, w - 1),
                        (i64::from(y) + dy).clamp(0, h - 1),
                    );
                    image.get_pixel(u as u32, v as u32).0[0]
                })
                .collect();
            window.sort_unstable();
            Luma([window[window.len() / 2]])
        })
    }

    #[rstest]
    #[case(20, 9, 1)]
    #[case(33, 17, 1)]
    #[case(16, 16, 2)]
    #[case(37, 11, 2)]
    #[case(13, 9, 3)]
    #[case(1, 1, 1)]
    #[case(2, 3, 2)]
    fn the_median_equals_the_sorted_window(#[case] w: u32, #[case] h: u32, #[case] radius: u32) {
        let image = noise(w, h);
        assert_eq!(
            median_blur(&image, radius),
            naive(&image, i64::from(radius))
        );
    }

    /// The sorted window of one channel of `raw` with replicated edges.
    fn naive_byte(raw: &[u8], (w, h, cn): (usize, usize, usize), at: usize, radius: isize) -> u8 {
        let (x, y, c) = (at / cn % w, at / cn / w, at % cn);
        let mut window: Vec<u8> = (-radius..=radius)
            .flat_map(|dy| (-radius..=radius).map(move |dx| (dx, dy)))
            .map(|(dx, dy)| {
                let u = x.saturating_add_signed(dx).min(w - 1);
                let v = y.saturating_add_signed(dy).min(h - 1);
                raw[(v * w + u) * cn + c]
            })
            .collect();
        window.sort_unstable();
        window[window.len() / 2]
    }

    /// Every channel count, rows shorter than a lane group, rows that are a whole number of groups and rows
    /// with a remainder, and pictures shorter than the window.
    #[rstest]
    fn interleaved_channels_equal_the_sorted_window(
        #[values(1, 2, 5, 8, 16, 17, 47)] w: u32,
        #[values(1, 2, 6)] h: u32,
        #[values(1, 2)] radius: u32,
    ) {
        check_channels::<image::Rgb<u8>>(w, h, radius);
        check_channels::<image::Rgba<u8>>(w, h, radius);
        check_channels::<image::LumaA<u8>>(w, h, radius);
        check_channels::<Luma<u8>>(w, h, radius);
    }

    fn check_channels<P: Pixel<Subpixel = u8>>(w: u32, h: u32, radius: u32) {
        let cn = usize::from(P::CHANNEL_COUNT);
        let data = seeded(w * cn as u32, h, 0x0DD5_EED5).into_raw();
        let image = ImageBuffer::<P, Vec<u8>>::from_raw(w, h, data.clone()).expect("size");
        let size = (w as usize, h as usize, cn);
        let want: Vec<u8> = (0..data.len())
            .map(|at| naive_byte(&data, size, at, radius as isize))
            .collect();
        assert_eq!(median_blur(&image, radius).into_raw(), want);
    }

    /// The 0-1 principle: a comparison network selects the median of any input whose columns are sorted when it
    /// does so for every such input of zeros and ones, `SIDE + 1` choices of ones per column.
    fn selects_every_zero_one_median<const SIDE: usize, const N: usize>(
        median: fn(&mut [Lane; N]) -> Lane,
    ) {
        for case in 0..(SIDE + 1).pow(SIDE as u32) {
            let ones: [usize; SIDE] =
                std::array::from_fn(|c| case / (SIDE + 1).pow(c as u32) % (SIDE + 1));
            let mut wires: [Lane; N] = std::array::from_fn(|i| {
                Lane::from([u8::from(i % SIDE >= SIDE - ones[i / SIDE]); LANES])
            });
            let want = u8::from(ones.iter().sum::<usize>() > N / 2);
            assert_eq!(
                median(&mut wires),
                Lane::from([want; LANES]),
                "ones per column {ones:?}"
            );
        }
    }

    #[test]
    fn the_networks_select_the_median_of_sorted_columns() {
        selects_every_zero_one_median::<3, 9>(median_of_columns3);
        selects_every_zero_one_median::<5, 25>(median_of_columns5);
    }

    /// Every column of zeros and ones, which proves a comparison network by the 0-1 principle.
    fn sorts_every_column<const N: usize>(sort: fn(&mut [Lane; N])) {
        for case in 0..1_u32 << N {
            let mut column: [Lane; N] =
                std::array::from_fn(|i| Lane::from([(case >> i & 1) as u8; LANES]));
            sort(&mut column);
            let ones = case.count_ones() as usize;
            let want = std::array::from_fn(|i| Lane::from([u8::from(i >= N - ones); LANES]));
            assert_eq!(column, want, "case {case}");
        }
    }

    #[test]
    fn columns_are_sorted_ascending() {
        sorts_every_column(sort3);
        sorts_every_column(sort5);
    }

    #[test]
    fn colour_images_are_filtered_per_channel() {
        let grey = noise(21, 14);
        let rgb = RgbImage::from_fn(21, 14, |x, y| {
            let v = grey.get_pixel(x, y).0[0];
            Rgb([v, v.wrapping_add(80), 255 - v])
        });
        let filtered = median_blur(&rgb, 2);
        let red = GrayImage::from_fn(21, 14, |x, y| Luma([filtered.get_pixel(x, y).0[0]]));
        assert_eq!(red, naive(&grey, 2));
    }

    #[rstest]
    #[case(0, 5, 5)]
    #[case(2, 0, 5)]
    #[case(2, 5, 0)]
    fn a_zero_radius_or_empty_picture_is_returned_as_it_is(
        #[case] radius: u32,
        #[case] w: u32,
        #[case] h: u32,
    ) {
        let image = noise(w, h);
        assert_eq!(median_blur(&image, radius), image);
    }
}
