//! `pyrUp`: double both sides and smooth with the 1-4-6-4-1 binomial kernel.
//!
//! The results are bit-exact with `cv::pyrUp` and its default arguments. The picture is spread to every
//! second row and column with zeros between, and filtered with four times the 5 x 5 kernel. Per direction an
//! output pair is `(p + 6 q + r) / 8` and `4 (q + r) / 8` of three neighbouring source pixels; the weighted
//! sum of both directions is rounded as `(sum + 32) / 64`.
//!
//! At the borders OpenCV mirrors without repeating the edge before the first pixel (`p` of the first pixel
//! is the second one) and repeats the edge after the last one (`r` of the last pixel is itself).

use super::simd::pyramid_up as simd;
use crate::rows::for_each_band;
use image::{ImageBuffer, Pixel};

/// Doubles both sides and smooths with a binomial blur, bit-exact with `cv::pyrUp` and its default
/// arguments.
///
/// The output is `2 * width` by `2 * height`.
///
/// # Panics
///
/// If a side of the output does not fit in `u32`.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::pyramid::pyr_up;
///
/// let small = GrayImage::from_pixel(3, 2, Luma([40]));
/// let large = pyr_up(&small);
/// assert_eq!(large, GrayImage::from_pixel(6, 4, Luma([40])));
/// ```
#[must_use]
pub fn pyr_up<P>(image: &ImageBuffer<P, Vec<u8>>) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (w, h) = doubled(image.dimensions());
    let mut out = ImageBuffer::new(w, h);
    pyr_up_into(image, &mut out);
    out
}

/// [`pyr_up`] into an existing picture of twice the width and height; reusing `out` saves the allocation and
/// the zeroing of a new picture.
///
/// # Panics
///
/// If `out` is not `2 * width` by `2 * height`.
///
/// # Examples
///
/// ```
/// use image::RgbImage;
/// use oxipix_imgproc::pyramid::pyr_up_into;
///
/// let frame = RgbImage::new(4, 3);
/// let mut large = RgbImage::new(8, 6);
/// pyr_up_into(&frame, &mut large);
/// ```
pub fn pyr_up_into<P>(image: &ImageBuffer<P, Vec<u8>>, out: &mut ImageBuffer<P, Vec<u8>>)
where
    P: Pixel<Subpixel = u8>,
{
    let (w, h) = image.dimensions();
    assert_eq!(
        out.dimensions(),
        doubled((w, h)),
        "pyr_up writes a picture of twice the width and height"
    );
    if w == 0 || h == 0 {
        return;
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let (width, height) = (w as usize, h as usize);
    let raw = &image.as_raw()[..width * channels * height];
    let len = 4 * raw.len();
    double(raw, (width, height), P::CHANNEL_COUNT, &mut (**out)[..len]);
}

/// Both sides times two.
fn doubled((w, h): (u32, u32)) -> (u32, u32) {
    let twice = |v: u32| v.checked_mul(2).expect("twice the side fits in u32");
    (twice(w), twice(h))
}

/// [`filter`] for the channel count of the picture.
#[inline(always)]
fn double(raw: &[u8], size: (usize, usize), channels: u8, out: &mut [u8]) {
    match channels {
        1 => filter::<1>(raw, size, out, simd::gray, false, direct::<1>),
        2 => filter::<2>(raw, size, out, simd::gray_alpha, true, split::<2>),
        3 => filter::<3>(raw, size, out, simd::rgb, false, direct::<3>),
        // `image` pixels have 1 to 4 channels.
        _ => filter::<4>(raw, size, out, simd::rgba, true, split::<4>),
    }
}

/// Filters a picture of `C` channels into `out`, one band of output row pairs (one per source row) at a time.
fn filter<const C: usize>(
    raw: &[u8],
    (width, height): (usize, usize),
    out: &mut [u8],
    // Writes a prefix of an output row and returns its lanes; `horizontal` does the rest.
    prefix: fn(&[u16], &mut [u8]) -> usize,
    // Whether `horizontal` needs a scratch row (`halves`); `direct` does not, so none is allocated for it.
    scratch: bool,
    // Generic, so that each kernel is called directly and can be inlined.
    horizontal: impl Fn(&[u16], &mut [u8], &mut [u8]) + Sync,
) {
    let row_len = width * C;
    let out_row = 2 * row_len;
    // The mirrored pixel before the row and the repeated one after it, in lanes of the padded sums.
    let borders = [
        (0, (1.min(width - 1) + 1) * C),
        ((width + 1) * C, width * C),
    ];
    for_each_band(out, 2 * out_row, |first, band| {
        // The vertical sums of the upper and the lower output row, with one pixel on each side.
        let mut upper = vec![0u16; row_len + 2 * C];
        let mut lower = vec![0u16; row_len + 2 * C];
        let mut halves = vec![0u8; if scratch { out_row } else { 0 }];
        for (k, pair) in band.chunks_exact_mut(2 * out_row).enumerate() {
            let y = first + k;
            let above = if y == 0 { 1.min(height - 1) } else { y - 1 };
            let below = (y + 1).min(height - 1);
            let rows = [above, y, below].map(|row| &raw[row * row_len..][..row_len]);
            vertical(rows, &mut upper[C..][..row_len], &mut lower[C..][..row_len]);
            let (top, bottom) = pair.split_at_mut(out_row);
            for (sums, dst) in [(&mut upper, top), (&mut lower, bottom)] {
                for (to, from) in borders {
                    sums.copy_within(from..from + C, to);
                }
                let done = prefix(sums, dst);
                horizontal(&sums[done..], &mut halves, &mut dst[2 * done..]);
            }
        }
    });
}

/// `upper = a + 6 b + c` and `lower = 4 (b + c)`, element by element.
#[inline]
fn vertical([a, b, c]: [&[u8]; 3], upper: &mut [u16], lower: &mut [u16]) {
    let done = simd::vertical([a, b, c], upper, lower);
    let [a, b, c] = [a, b, c].map(|row| &row[done..]);
    scalar_vertical([a, b, c], &mut upper[done..], &mut lower[done..]);
}

/// [`vertical`] without explicit SIMD.
#[inline]
fn scalar_vertical([a, b, c]: [&[u8]; 3], upper: &mut [u16], lower: &mut [u16]) {
    let n = upper.len();
    let (a, b, c, lower) = (&a[..n], &b[..n], &c[..n], &mut lower[..n]);
    for i in 0..n {
        let (a, b, c) = (u16::from(a[i]), u16::from(b[i]), u16::from(c[i]));
        upper[i] = a + c + 6 * b;
        lower[i] = 4 * (b + c);
    }
}

/// Output pixels `2x` and `2x + 1` from pixels `x..x + 3` of the padded `sums`.
///
/// Like [`direct`], but the two kinds of output are first filtered lane by lane into `halves` (room for one
/// output row) and then interleaved pixel by pixel, which the compiler vectorises better for some counts.
#[inline]
fn split<const C: usize>(sums: &[u16], halves: &mut [u8], out: &mut [u8]) {
    let n = out.len() / 2;
    let (even, odd) = halves[..2 * n].split_at_mut(n);
    let (p, q, r) = (&sums[..n], &sums[C..][..n], &sums[2 * C..][..n]);
    for i in 0..n {
        even[i] = ((p[i] + r[i] + 6 * q[i] + 32) >> 6) as u8;
        odd[i] = ((q[i] + r[i] + 8) >> 4) as u8;
    }
    let (pairs, _) = out.as_chunks_mut::<C>().0.as_chunks_mut::<2>();
    let (even, odd) = (even.as_chunks::<C>().0, odd.as_chunks::<C>().0);
    for ((pair, e), o) in pairs.iter_mut().zip(even).zip(odd) {
        *pair = [*e, *o];
    }
}

/// Output pixels `2x` and `2x + 1` from pixels `x..x + 3` of the padded `sums`, a pair at a time.
#[inline]
fn direct<const C: usize>(sums: &[u16], _: &mut [u8], out: &mut [u8]) {
    let (pixels, _) = sums.as_chunks::<C>();
    let (out, _) = out.as_chunks_mut::<C>();
    let (pairs, _) = out.as_chunks_mut::<2>();
    let n = pairs.len();
    let (p, q, r) = (&pixels[..n], &pixels[1..][..n], &pixels[2..][..n]);
    for (((pair, p), q), r) in pairs.iter_mut().zip(p).zip(q).zip(r) {
        for k in 0..C {
            pair[0][k] = ((p[k] + r[k] + 6 * q[k] + 32) >> 6) as u8;
            pair[1][k] = ((q[k] + r[k] + 8) >> 4) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::pyramid::golden_input;
    use crate::testing::noise;
    use image::{GrayImage, Luma, LumaA, Rgb, RgbImage, Rgba};
    use rstest::rstest;

    /// Four times the 5 x 5 binomial kernel over the picture spread to the even rows and columns, in f64.
    fn reference(image: &GrayImage, x: i64, y: i64) -> f64 {
        // The source pixel at index `i` of the spread axis of `2 len` pixels, mirrored without repeating the
        // edge, or `None` for the zeros at the odd indices.
        let at = |i: i64, len: i64| {
            let i = i.abs();
            let i = i.min(4 * len - 2 - i);
            (i % 2 == 0).then_some((i / 2) as u32)
        };
        let (w, h) = (i64::from(image.width()), i64::from(image.height()));
        let k = [1.0, 4.0, 6.0, 4.0, 1.0];
        let mut sum = 0.0;
        for (j, kj) in k.iter().enumerate() {
            for (i, ki) in k.iter().enumerate() {
                if let (Some(px), Some(py)) = (at(x + i as i64 - 2, w), at(y + j as i64 - 2, h)) {
                    sum += kj * ki * f64::from(image.get_pixel(px, py).0[0]);
                }
            }
        }
        sum / 64.0
    }

    #[rstest]
    #[case(32, 24)]
    #[case(33, 25)]
    #[case(1, 1)]
    #[case(1, 9)]
    #[case(9, 1)]
    #[case(2, 2)]
    #[case(2, 5)]
    #[case(131, 7)]
    fn sizes_double_and_values_follow_the_kernel(#[case] w: u32, #[case] h: u32) {
        let image = noise(w, h, 17);
        let large = pyr_up(&image);
        assert_eq!(large.dimensions(), (2 * w, 2 * h));
        for (x, y, p) in large.enumerate_pixels() {
            let want = reference(&image, i64::from(x), i64::from(y));
            assert_eq!(f64::from(p.0[0]), (want + 0.5).floor(), "({x},{y})");
        }
    }

    /// Outputs of `cv::pyrUp` from OpenCV 5.1.0 on [`golden_input`].
    #[test]
    fn matches_opencv_golden_values() {
        let grey = [
            42, 52, 81, 129, 171, 186, 68, 76, 100, 144, 183, 196, 106, 110, 129, 166, 200, 212,
            119, 122, 138, 173, 206, 217,
        ];
        assert_eq!(pyr_up(&golden_input::<Luma<u8>>(3, 2)).into_raw(), grey);
        let rgb = [
            33, 72, 186, 60, 91, 196, 101, 120, 212, 115, 129, 217, 33, 72, 186, 60, 91, 196, 101,
            120, 212, 115, 129, 217,
        ];
        assert_eq!(pyr_up(&golden_input::<Rgb<u8>>(2, 1)).into_raw(), rgb);
        assert_eq!(
            pyr_up(&golden_input::<Luma<u8>>(1, 3)).into_raw(),
            [17, 17, 29, 29, 62, 62, 114, 114, 160, 160, 175, 175]
        );
        // One row of input: both output rows are the same.
        let grey_alpha = [48, 69, 90, 84, 148, 120, 152, 166, 135, 204, 129, 217];
        assert_eq!(
            pyr_up(&golden_input::<LumaA<u8>>(3, 1)).into_raw(),
            grey_alpha.repeat(2)
        );
        let rgba = [
            36, 94, 162, 112, 67, 135, 149, 109, 114, 197, 130, 105, 129, 217, 123, 103,
        ];
        assert_eq!(
            pyr_up(&golden_input::<Rgba<u8>>(2, 1)).into_raw(),
            rgba.repeat(2)
        );
        assert_eq!(pyr_up(&golden_input::<Luma<u8>>(1, 1)).into_raw(), [5; 4]);
    }

    /// A pseudo-random `u8` sequence of `len` elements.
    fn bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 32) as u8
            })
            .collect()
    }

    /// The explicit SIMD prefix and the scalar rest give the same row as the scalar code alone, for the
    /// vertical and the horizontal pass, on every size around the steps of the kernels.
    #[rstest]
    #[case::gray(1, simd::gray, direct::<1>)]
    #[case::gray_alpha(2, simd::gray_alpha, split::<2>)]
    #[case::rgb(3, simd::rgb, direct::<3>)]
    #[case::rgba(4, simd::rgba, split::<4>)]
    fn simd_prefix_equals_the_scalar_code(
        #[case] c: usize,
        #[case] prefix: fn(&[u16], &mut [u8]) -> usize,
        #[case] rest: fn(&[u16], &mut [u8], &mut [u8]),
    ) {
        for width in 1..=80 {
            let lanes = width * c;
            let rows: Vec<Vec<u8>> = (0..3).map(|k| bytes(lanes, 7 * width as u64 + k)).collect();
            let rows = [&rows[0][..], &rows[1], &rows[2]];
            let (mut sums, mut lower) = (vec![0u16; lanes + 2 * c], vec![0u16; lanes]);
            let (mut want_sums, mut want_lower) = (sums.clone(), lower.clone());
            let done = simd::vertical(rows, &mut sums[c..][..lanes], &mut lower);
            assert!(done <= lanes && done.is_multiple_of(16), "width {width}");
            let [a, b, c_] = rows.map(|row| &row[done..]);
            scalar_vertical(
                [a, b, c_],
                &mut sums[c + done..][..lanes - done],
                &mut lower[done..],
            );
            scalar_vertical(rows, &mut want_sums[c..][..lanes], &mut want_lower);
            assert_eq!((&sums, &lower), (&want_sums, &want_lower), "width {width}");

            let (mut halves, mut got) = (vec![0u8; 2 * lanes], vec![0u8; 2 * lanes]);
            let mut want = got.clone();
            let done = prefix(&want_sums, &mut got);
            assert!(done <= lanes && done.is_multiple_of(c), "width {width}");
            rest(&want_sums[done..], &mut halves, &mut got[2 * done..]);
            rest(&want_sums, &mut halves, &mut want);
            assert_eq!(got, want, "{c} channels, width {width}");
        }
    }

    /// Row lengths that are not a multiple of any step, with extreme values.
    #[test]
    fn extreme_values_do_not_overflow() {
        for value in [0, 255] {
            let image = RgbImage::from_pixel(37, 5, Rgb([value; 3]));
            assert!(pyr_up(&image).iter().all(|&v| v == value));
        }
    }

    #[test]
    fn colour_channels_are_independent() {
        let grey = noise(23, 6, 4);
        let want = pyr_up(&grey);
        let rgb = pyr_up(&RgbImage::from_fn(23, 6, |x, y| {
            Rgb([1, grey.get_pixel(x, y).0[0], 2])
        }));
        assert!(
            rgb.enumerate_pixels()
                .all(|(x, y, p)| p.0 == [1, want.get_pixel(x, y).0[0], 2])
        );
    }

    #[test]
    fn writing_into_a_picture_overwrites_every_pixel() {
        let image = noise(11, 5, 2);
        let mut out = GrayImage::from_pixel(22, 10, Luma([255]));
        pyr_up_into(&image, &mut out);
        assert_eq!(out, pyr_up(&image));
    }

    #[test]
    fn an_empty_picture_stays_empty() {
        assert_eq!(pyr_up(&GrayImage::new(0, 5)).dimensions(), (0, 10));
        assert_eq!(pyr_up(&GrayImage::new(3, 0)).dimensions(), (6, 0));
    }

    #[test]
    #[should_panic(expected = "twice the width and height")]
    fn a_destination_of_another_size_is_rejected() {
        pyr_up_into(&GrayImage::new(3, 3), &mut GrayImage::new(6, 5));
    }
}
