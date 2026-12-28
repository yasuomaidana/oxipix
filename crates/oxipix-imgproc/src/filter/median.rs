//! Median filter on 8-bit images with a square window.
//!
//! Windows of 3x3 and 5x5 work on the interleaved bytes: the neighbours of a byte are `channels` bytes apart,
//! so no plane is split off. Two output rows are computed together, because their windows share all rows but one:
//! a comparison network finds which of the shared values can still be a median, and a second one selects each
//! median from those and the window's own row (`median3.rs`, `median5.rs`). Both place 16 neighbouring bytes at
//! a time, with byte-wise vector `min` / `max` (NEON, SSE2). Rows run in bands on the worker threads
//! (`parallel`). Larger windows fall back to selecting the middle value of each window. Pixels outside the
//! picture repeat the nearest edge pixel.

use lanes::Lanes;
pub(super) mod lanes;

use super::median3::band3;
use super::median5::band5;
use crate::bands::{OutBuf, filled, for_each_taken_band};
use image::{ImageBuffer, Pixel};
use wide::u8x32;

/// Bytes a network step handles at once.
pub(super) const LANES: usize = 32;

/// Output bytes from which the rows are split into bands.
const PARALLEL_FROM: usize = 1 << 14;

pub(super) type Lane = u8x32;

/// `values[a] = min(values[a], values[b])` and `values[b] = max(..)` for every lane, with literal indices so
/// the lanes stay in vector registers.
#[inline(always)]
pub(super) fn exchange<L: Lanes, const N: usize>(values: &mut [L; N], a: usize, b: usize) {
    let (x, y) = (values[a], values[b]);
    values[a] = x.lower(y);
    values[b] = x.upper(y);
}

/// `[f(0), f(1), ...]` written out: around vector loads the compiler does not unroll `array::from_fn`, and builds
/// the lanes in a loop through the stack.
macro_rules! listed {
    ($f:ident; $($i:literal)*) => {
        [$($f($i)),*]
    };
}
pub(super) use listed;

/// The picture and the window of one call, in bytes.
#[derive(Clone, Copy)]
pub(super) struct Rows<'a> {
    data: &'a [u8],
    pub(super) row_len: usize,
    height: usize,
    channels: usize,
    /// Whether the bands may take the lanes that need a run-time check of the CPU. Only x86_64 has such lanes.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(super) wide: bool,
}

impl<'a> Rows<'a> {
    /// Row `y + k - radius`, clamped to the picture.
    pub(super) fn window(self, y: usize, k: usize, radius: usize) -> &'a [u8] {
        let row = (y + k).saturating_sub(radius).min(self.height - 1);
        &self.data[row * self.row_len..][..self.row_len]
    }
}

/// Starts of the lane groups that cover `len >= LANES` bytes; the last one overlaps the one before it.
#[inline(always)]
pub(super) fn groups(len: usize) -> impl Iterator<Item = usize> {
    (0..len.div_ceil(LANES)).map(move |i| (i * LANES).min(len - LANES))
}

#[inline(always)]
pub(super) fn load<L: Lanes>(row: &[u8], at: usize) -> L {
    let bytes: [u8; LANES] = *row[at..].first_chunk().expect("a whole lane group");
    L::from_bytes(bytes)
}

/// Fills the `pad` bytes on both sides of the `len` bytes of `line` with copies of its edge pixels.
#[inline(always)]
pub(super) fn repeat_edges(line: &mut [u8], pad: usize, len: usize, channels: usize) {
    let end = pad + len;
    for i in 0..pad {
        line[pad - 1 - i] = line[pad - 1 - i + channels];
        line[end + i] = line[end + i - channels];
    }
}

/// One function per window and channel count.
type Band = for<'a> fn(Rows<'_>, usize, OutBuf<'a>) -> &'a mut [u8];

/// The band function for `radius` 1 or 2 and the 1 to 4 channels of an `image` pixel.
fn band_for(radius: usize, channels: usize) -> Band {
    let bands: [Band; 4] = if radius == 1 {
        [band3::<1>, band3::<2>, band3::<3>, band3::<4>]
    } else {
        [band5::<1>, band5::<2>, band5::<3>, band5::<4>]
    };
    bands[channels - 1]
}

/// Median with the networks, `radius` 1 or 2, for rows of at least [`LANES`] bytes.
fn network_rows(rows: Rows<'_>, radius: usize) -> Vec<u8> {
    let band = band_for(radius, rows.channels);
    // The bands count in pairs of rows.
    let unit = 2 * rows.row_len;
    filled(rows.data.len(), |out| {
        for_each_taken_band(PARALLEL_FROM, out, unit, &|first, part| {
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
            wide: true,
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
        wide: true,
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
    use crate::filter::{median3, median5};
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

    /// The bands with and without the lanes that need a run-time check, on every group of a row: the first,
    /// those inside it and the ones at its end.
    #[rstest]
    #[case(90, 9)]
    #[case(21, 8)]
    #[case(12, 5)]
    fn the_wide_and_the_portable_lanes_agree(#[case] width: usize, #[case] height: usize) {
        let picture = seeded(width as u32 * 3, height as u32, 7).into_raw();
        let rows = |wide: bool| Rows {
            data: &picture,
            row_len: width * 3,
            height,
            channels: 3,
            wide,
        };
        let bands: [Band; 2] = [median3::band3::<3>, median5::band5::<3>];
        for (band, radius) in bands.into_iter().zip([1, 2]) {
            let [wide, portable] =
                [true, false].map(|wide| filled(picture.len(), |out| band(rows(wide), 0, out)));
            let size = (width, height, 3);
            let want: Vec<u8> = (0..picture.len())
                .map(|at| naive_byte(&picture, size, at, radius))
                .collect();
            assert_eq!(portable, want);
            assert_eq!(wide, want);
        }
    }

    #[test]
    fn the_networks_select_the_median() {
        gives_the_middle_ranks::<2, 6, 4>(median3::shared_middle, 1);
        selects_the_median::<4, 7>(median3::select_median);
        gives_the_middle_ranks::<4, 20, 6>(median5::shared_middle, 7);
        selects_the_median::<6, 11>(median5::select_median);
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

    /// Every width around the lane group, so that each way a row can end after whole groups is covered.
    #[test]
    fn every_row_length_equals_the_sorted_window() {
        for w in 1..=100 {
            check_channels::<Luma<u8>>(w, 4, 1);
            check_channels::<image::Rgb<u8>>(w, 3, 1);
        }
        for w in 1..=40 {
            check_channels::<image::LumaA<u8>>(w, 3, 1);
            check_channels::<image::Rgba<u8>>(w, 4, 1);
        }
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

    /// Byte `at` of an ascending run of `len` zeros and ones with `ones` ones, in every lane.
    fn ascending(len: usize, ones: usize, at: usize) -> Lane {
        Lane::from([u8::from(at >= len - ones); LANES])
    }

    /// The 0-1 principle on every input of a shared network: `SIDE` sorted columns of `H` values, of which the
    /// ranks from `first` on must come out.
    pub(crate) fn gives_the_middle_ranks<const H: usize, const IN: usize, const OUT: usize>(
        network: fn(&mut [Lane; IN]) -> [Lane; OUT],
        first: usize,
    ) {
        let columns = (IN / H) as u32;
        for case in 0..(H + 1).pow(columns) {
            let ones = |c: usize| case / (H + 1).pow(c as u32) % (H + 1);
            let mut wires = std::array::from_fn(|i| ascending(H, ones(i / H), i % H));
            let total = (0..IN / H).map(ones).sum();
            let want = std::array::from_fn(|r| ascending(IN, total, first + r));
            assert_eq!(network(&mut wires), want, "case {case}");
        }
    }

    /// Every ascending shared middle of `SHARED` values with every row of the window of one output: the median
    /// is the middle one of them all.
    pub(crate) fn selects_the_median<const SHARED: usize, const IN: usize>(
        network: fn(&mut [Lane; IN]) -> Lane,
    ) {
        for shared in 0..=SHARED {
            for row in 0..1_usize << (IN - SHARED) {
                let mut wires = std::array::from_fn(|i| {
                    if i < SHARED {
                        ascending(SHARED, shared, i)
                    } else {
                        Lane::from([(row >> (i - SHARED) & 1) as u8; LANES])
                    }
                });
                let want = u8::from(shared + row.count_ones() as usize >= IN.div_ceil(2));
                assert_eq!(
                    network(&mut wires),
                    Lane::from([want; LANES]),
                    "shared {shared} row {row}"
                );
            }
        }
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
