//! Box windows of any size at a cost that hardly grows with it.
//!
//! Along a row the sum of a window is made of the sums of its two halves, so a window of `n` pixels takes about
//! `log2(n)` passes, each a plain loop over shifted copies of the row. Down the columns one row enters the sum and one
//! leaves it. The mean is rounded after each direction, as in the general separable path, which gives the same bytes.
//!
//! Only the rows that the columns still need are kept, in a ring per band, instead of a whole intermediate picture.

use super::simd;
use crate::bands::{OutBuf, filled, for_each_band_within_limit};
use crate::rows::{PARALLEL_MIN_ELEMENTS, accumulate, clamp_row, pad_row};
use image::{ImageBuffer, Pixel};

/// The mean of every `2 * radius + 1` square window, for a radius up to [`super::MAX_RADIUS`].
pub(super) fn blur<P>(image: &ImageBuffer<P, Vec<u8>>, radius: usize) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (width, height) = image.dimensions();
    let channels = usize::from(P::CHANNEL_COUNT);
    let row_len = width as usize * channels;
    let data = &image.as_raw()[..row_len * height as usize];
    let out = if radius == 0 || data.is_empty() {
        data.to_vec()
    } else {
        let picture = Picture {
            data,
            row_len,
            channels,
            radius,
            mean: Mean::new(2 * radius + 1, row_len),
        };
        let unit = unit_rows(radius);
        filled(data.len(), |out| {
            let threshold = threshold(data.len());
            for_each_band_within_limit(threshold, out, unit * row_len, |first, band| {
                picture.blur(first * unit, band)
            })
        })
    };
    ImageBuffer::from_raw(width, height, out).expect("same length as the input buffer")
}

/// Rows that are handed out together. A band filters the rows around its first one again, so it should be longer than
/// the window, but large windows must leave a band for every thread.
fn unit_rows(radius: usize) -> usize {
    let side = 2 * radius + 1;
    (4 * side).min(side.max(128))
}

/// Output bytes from which a picture of `len` bytes is split. One thread, in a pool or outside, gets it whole, because
/// every band filters some rows of its neighbour again. A small picture does not ask for the number of threads: the
/// question starts the global pool.
fn threshold(len: usize) -> usize {
    #[cfg(feature = "parallel")]
    if len >= PARALLEL_MIN_ELEMENTS && rayon::current_num_threads() == 1 {
        return usize::MAX;
    }
    let _ = len;
    PARALLEL_MIN_ELEMENTS
}

/// What every band reads.
struct Picture<'a> {
    data: &'a [u8],
    row_len: usize,
    channels: usize,
    radius: usize,
    mean: Mean,
}

impl Picture<'_> {
    /// The row `dy` below row `y`, or the nearest one when that is outside the picture.
    fn clamp(&self, y: usize, dy: isize) -> usize {
        clamp_row(y, dy, self.data.len() / self.row_len)
    }

    /// Fills `band`, which starts at row `first`.
    fn blur<'b>(&self, first: usize, band: OutBuf<'b>) -> &'b mut [u8] {
        let radius = self.radius as isize;
        let mut across = Across::new(self, first);
        // Every row moves the sums down by one, so they begin with the window of the row above.
        let mut sums = vec![0; self.row_len];
        across.reach(self.clamp(first, radius));
        for dy in -radius - 1..radius {
            accumulate(&mut sums, across.row(self.clamp(first, dy)), 1);
        }
        band.write_rows(self.row_len, |k, out| {
            let y = first + k;
            across.reach(self.clamp(y, radius));
            let enters = across.row(self.clamp(y, radius));
            let leaves = across.row(self.clamp(y, -radius - 1));
            out.fill_zeroed(|out| simd::slide(&mut sums, enters, leaves, &self.mean, out))
        })
    }
}

/// Rows with the mean along the row, as many as one window and the row that leaves it.
struct Across<'a> {
    picture: &'a Picture<'a>,
    /// Row `y` of the picture is in slot `y % slots`.
    ring: Vec<u8>,
    slots: usize,
    /// The next row to filter.
    next: usize,
    padded: Vec<u8>,
    sums: Vec<u16>,
    doubled: Vec<u16>,
}

impl<'a> Across<'a> {
    /// The rows from the one that leaves the window of row `first` on.
    fn new(picture: &'a Picture<'a>, first: usize) -> Self {
        let slots = 2 * picture.radius + 2;
        let widest = picture.row_len + 2 * picture.radius * picture.channels;
        Self {
            picture,
            ring: vec![0; slots * picture.row_len],
            slots,
            next: first.saturating_sub(picture.radius + 1),
            padded: Vec::with_capacity(widest),
            sums: vec![0; widest],
            doubled: vec![0; widest],
        }
    }

    /// Row `y`, which must be one of the last that were filtered.
    fn row(&self, y: usize) -> &[u8] {
        let row_len = self.picture.row_len;
        &self.ring[y % self.slots * row_len..][..row_len]
    }

    /// Filters the rows up to `last`.
    fn reach(&mut self, last: usize) {
        while self.next <= last {
            self.filter(self.next);
            self.next += 1;
        }
    }

    /// Fills the slot of row `y`.
    fn filter(&mut self, y: usize) {
        let Picture {
            data,
            row_len,
            channels,
            radius,
            ref mean,
        } = *self.picture;
        let source = &data[y * row_len..][..row_len];
        pad_row(source, channels, radius, &mut self.padded);
        let side = 2 * radius + 1;
        // The bits of `side` after the first say whether a window of twice the width gets one more pixel.
        let mut width = 1;
        for bit in (0..side.ilog2()).rev() {
            let odd = side >> bit & 1;
            let last = (odd == 1).then(|| &self.padded[2 * width * channels..]);
            let reach = width * channels;
            let whole = 2 * width + odd;
            let out = &mut self.doubled[..self.padded.len() - (whole - 1) * channels];
            if width == 1 {
                simd::double(&self.padded, reach, last, out);
            } else {
                simd::double(&self.sums, reach, last, out);
            }
            std::mem::swap(&mut self.sums, &mut self.doubled);
            width = whole;
        }
        let slot = &mut self.ring[y % self.slots * row_len..][..row_len];
        simd::round(&self.sums, mean, slot);
    }
}

/// Division of a sum of `side` bytes by `side`, rounded to the nearest: `(sum + bias) * factor >> 16 >> shift`.
pub(super) struct Mean {
    bias: u16,
    /// The same factor for every lane. The compiler does not see that one number fits 16 bits and would multiply in 32.
    factors: Vec<u16>,
    shift: u32,
}

impl Mean {
    /// For an odd `side` from 3 to 257 and rows of `row_len` bytes.
    fn new(side: usize, row_len: usize) -> Self {
        let shift = side.ilog2();
        let one = 1 << (16 + shift);
        let factor = (one + side / 2) / side;
        // A factor that was rounded down needs a sum that is one larger.
        let bias = side / 2 + usize::from(factor * side < one);
        Self {
            bias: bias as u16,
            factors: vec![factor as u16; row_len],
            shift,
        }
    }

    /// The mean of a sum of at most `255 * side`. Only for a side of 257 the bias can pass 16 bits, and the largest number
    /// gives the right mean there too.
    #[inline(always)]
    fn of(&self, sum: u16, factor: u16) -> u8 {
        let product = u32::from(sum.saturating_add(self.bias)) * u32::from(factor);
        ((product >> 16) as u16 >> self.shift) as u8
    }
}

/// `out[i]` is the sum of the window of twice the width that begins at `i`: `half[i] + half[i + reach]`, and the pixel
/// after them, `last[i]`, when the width is odd.
#[inline(always)]
pub(super) fn double<T: Copy + Into<u16>>(
    half: &[T],
    reach: usize,
    last: Option<&[u8]>,
    out: &mut [u16],
) {
    let sums = out.iter_mut().zip(half).zip(&half[reach..]);
    if let Some(last) = last {
        for (((out, &a), &b), &c) in sums.zip(last) {
            *out = a.into() + b.into() + u16::from(c);
        }
    } else {
        for ((out, &a), &b) in sums {
            *out = a.into() + b.into();
        }
    }
}

/// Writes the mean of every sum.
#[inline(always)]
pub(super) fn round(sums: &[u16], mean: &Mean, out: &mut [u8]) {
    for ((out, &sum), &factor) in out.iter_mut().zip(sums).zip(&mean.factors) {
        *out = mean.of(sum, factor);
    }
}

/// Moves the sums of the columns one row down, `enters` comes in and `leaves` goes out, and writes their means.
#[inline(always)]
pub(super) fn slide(sums: &mut [u16], enters: &[u8], leaves: &[u8], mean: &Mean, out: &mut [u8]) {
    let rows = enters.iter().zip(leaves).zip(&mean.factors);
    for ((out, sum), ((&new, &old), &factor)) in out.iter_mut().zip(sums).zip(rows) {
        // The sum with both rows can pass 16 bits for the largest window; without the old one it does not.
        *sum = sum.wrapping_add(new.into()).wrapping_sub(old.into());
        *out = mean.of(*sum, factor);
    }
}

#[cfg(test)]
mod tests {
    use super::super::{MAX_RADIUS, finish, separable, simd};
    use super::*;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use image::{GrayImage, Luma, LumaA, Rgb, Rgba};
    use rstest::rstest;

    /// Every sum of every window, against the division and against the `f32` rounding of the general path.
    #[test]
    fn the_mean_of_every_sum_is_rounded_to_the_nearest() {
        for side in (3..=2 * MAX_RADIUS as usize + 1).step_by(2) {
            let sums: Vec<u16> = (0..=255 * side as u16).collect();
            let mut got = vec![0; sums.len()];
            simd::round(&sums, &Mean::new(side, sums.len()), &mut got);
            let exact = |sum: &u16| ((usize::from(*sum) + side / 2) / side) as u8;
            assert_eq!(got, sums.iter().map(exact).collect::<Vec<_>>(), "{side}");
            let mut general = vec![0; sums.len()];
            finish(&sums, 1.0 / side as f32, &mut general);
            assert_eq!(got, general, "{side}");
        }
    }

    /// The definition, one window at a time: the rounded mean along the rows, then down the columns.
    fn by_definition(image: &GrayImage, radius: i64) -> GrayImage {
        let pass = |image: &GrayImage, (dx, dy): (i64, i64)| {
            let (w, h) = (i64::from(image.width()), i64::from(image.height()));
            GrayImage::from_fn(image.width(), image.height(), |x, y| {
                let at = |t: i64| {
                    let x = (i64::from(x) + t * dx).clamp(0, w - 1) as u32;
                    let y = (i64::from(y) + t * dy).clamp(0, h - 1) as u32;
                    i64::from(image.get_pixel(x, y).0[0])
                };
                let sum: i64 = (-radius..=radius).map(at).sum();
                Luma([((sum + radius) / (2 * radius + 1)) as u8])
            })
        };
        pass(&pass(image, (1, 0)), (0, 1))
    }

    /// Widths below one vector, odd ones and vectors with a tail; windows larger than the picture.
    #[rstest]
    fn every_byte_equals_the_definition(
        #[values((1, 1), (1, 9), (7, 1), (15, 4), (16, 5), (33, 40), (67, 31))] size: (u32, u32),
        #[values(0, 1, 2, 3, 7, 15, 16, 40, 128)] radius: u32,
    ) {
        let image = noise(size.0, size.1, 9);
        let want = by_definition(&image, i64::from(radius));
        assert_eq!(blur(&image, radius as usize), want);
    }

    /// `picture` is filled with noise and blurred on one band and on many.
    fn equals_the_general_path<P>(width: u32, height: u32, radius: u32)
    where
        P: Pixel<Subpixel = u8> + PartialEq + std::fmt::Debug,
    {
        let bytes = noise(width * u32::from(P::CHANNEL_COUNT), height, 21).into_raw();
        let image = ImageBuffer::<P, _>::from_raw(width, height, bytes).expect("the size");
        let want = separable(&image, &vec![1; 2 * radius as usize + 1]);
        for min in [0, usize::MAX] {
            let got = with_min_elements(min, || blur(&image, radius as usize));
            assert_eq!(got, want, "{width}x{height}, radius {radius}, from {min}");
        }
    }

    #[rstest]
    fn every_radius_and_channel_count_equals_the_general_path(
        #[values(
            equals_the_general_path::<Luma<u8>>,
            equals_the_general_path::<LumaA<u8>>,
            equals_the_general_path::<Rgb<u8>>,
            equals_the_general_path::<Rgba<u8>>
        )]
        check: fn(u32, u32, u32),
    ) {
        for radius in (0..=20).chain([31, 32, 63, 64, 100, 127, 128]) {
            check(23, 37, radius);
        }
        // Several bands, with a rest.
        check(5, 700, 1);
        check(5, 700, 15);
        check(3, 700, 128);
    }

    #[test]
    fn the_largest_sums_do_not_overflow() {
        for radius in [127, 128] {
            let mut image = GrayImage::from_pixel(300, 300, Luma([255]));
            assert_eq!(blur(&image, radius), image);
            // White rows enter while black ones leave.
            image.iter_mut().take(300 * 150).for_each(|v| *v = 0);
            assert_eq!(
                blur(&image, radius),
                separable(&image, &vec![1; 2 * radius + 1])
            );
        }
    }

    #[test]
    fn bytes_behind_the_picture_are_ignored() {
        let image = noise(9, 7, 2);
        let mut bytes = image.clone().into_raw();
        bytes.extend([255; 5]);
        let longer = GrayImage::from_raw(9, 7, bytes).expect("a longer buffer is allowed");
        for radius in [0, 2] {
            assert_eq!(blur(&longer, radius), blur(&image, radius));
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn a_pool_of_one_thread_gets_the_whole_picture() {
        let threshold_in = |threads| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
            let pool = pool.build().expect("a pool");
            pool.install(|| threshold(PARALLEL_MIN_ELEMENTS))
        };
        assert_eq!(threshold_in(1), usize::MAX);
        assert_eq!(threshold_in(2), PARALLEL_MIN_ELEMENTS);
    }
}
