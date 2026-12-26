//! Image pyramids: [`pyr_down`] and [`pyr_up`].
//!
//! `pyrDown`: smooth with the 1-4-6-4-1 binomial kernel and keep every second row and column.
//!
//! The results are bit-exact with `cv::pyrDown` and its default arguments: pixels outside the picture mirror
//! the inside without repeating the edge pixel (`BORDER_REFLECT_101`, `dcb|abcd|cba`), and each output value
//! is the 5 x 5 weighted sum, plus 128, divided by 256.
//!
//! Only the kept rows are filtered. The vertical pass sums five rows into 16-bit lanes (at most 255 * 16),
//! and the horizontal pass sums five pixels of that row at every second column (at most 255 * 256 + 128,
//! which still fits). On aarch64 the horizontal pass uses NEON; on x86-64 with AVX2 (detected at run time) the
//! vertical pass and the horizontal pass of one and four channels do. The results equal the scalar code's.

pub use super::pyramid_up::{pyr_up, pyr_up_into};
use super::simd::pyramid as simd;
use crate::bands::{OutBuf, filled, for_each_short_band};
use image::{ImageBuffer, Pixel};

/// Halves both sides (rounding up) after a binomial blur, bit-exact with `cv::pyrDown` and its default
/// arguments (`BORDER_REFLECT_101`).
///
/// The output is `width.div_ceil(2)` by `height.div_ceil(2)`; an empty picture is returned unchanged.
#[must_use]
pub fn pyr_down<P>(image: &ImageBuffer<P, Vec<u8>>) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return image.clone();
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let (width, height) = (w as usize, h as usize);
    let (out_w, out_h) = (w.div_ceil(2) as usize, h.div_ceil(2) as usize);
    let raw = &image.as_raw()[..width * channels * height];
    let out = filled(out_w * channels * out_h, |out| {
        halve(raw, (width, height), P::CHANNEL_COUNT, out)
    });
    ImageBuffer::from_raw(out_w as u32, out_h as u32, out).expect("out_w * out_h * channels bytes")
}

/// Output elements from which the bands run in parallel: the kernel is fast, so pictures far smaller than the
/// shared threshold of the other filters still gain (OpenCV also splits a 256 x 256 picture). On x86-64 the
/// AVX2 kernel finishes a gray 128 x 128 output in less time than the pool needs to wake up.
const PARALLEL_MIN: usize = if cfg!(all(
    feature = "apple-pool",
    feature = "parallel",
    target_vendor = "apple"
)) {
    1 << 14
} else {
    1 << 15
};

/// [`PARALLEL_MIN`], except that a rayon pool of one thread keeps the work on its thread: the caller asked for one
/// thread, and the Apple pool has threads of its own.
fn parallel_min() -> usize {
    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    if oxipix_core::rows::on_pool_thread() && rayon::current_num_threads() == 1 {
        return usize::MAX;
    }
    PARALLEL_MIN
}

/// Pixels of room after the right border of the row of vertical sums.
const SPARE: usize = 32;

/// Index `i` mirrored into `0..len` without repeating the edge (`BORDER_REFLECT_101`).
#[inline]
pub(crate) fn reflect_101(i: isize, len: usize) -> usize {
    // Almost every index is inside, and the folding below costs a division.
    if (0..len as isize).contains(&i) {
        return i as usize;
    }
    if len == 1 {
        return 0;
    }
    let period = 2 * (len as isize - 1);
    let i = i.rem_euclid(period);
    i.min(period - i) as usize
}

/// [`filter`] for the channel count of the picture. A constant count lets the compiler work on whole pixels.
#[inline(always)]
fn halve<'a>(
    raw: &[u8],
    (width, height): (usize, usize),
    channels: u8,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    match channels {
        1 => filter::<1>(raw, width, height, out, simd::gray),
        2 => filter::<2>(raw, width, height, out, simd::gray_alpha),
        3 => filter::<3>(raw, width, height, out, simd::rgb),
        // `image` pixels have 1 to 4 channels.
        _ => filter::<4>(raw, width, height, out, simd::rgba),
    }
}

/// Filters a `width` x `height` picture of `C` channels into `out`, one band of output rows at a time.
fn filter<'a, const C: usize>(
    raw: &[u8],
    width: usize,
    height: usize,
    out: OutBuf<'a>,
    // Generic, so that each kernel is called directly and can be inlined.
    vectored: impl for<'b> Fn(
        &[u16],
        OutBuf<'b>,
        &dyn for<'c> Fn(&[u16], OutBuf<'c>) -> &'c mut [u8],
    ) -> &'b mut [u8]
    + Sync,
) -> &'a mut [u8] {
    let row_len = width * C;
    let out_row = width.div_ceil(2) * C;
    // Where each of the two mirrored pixels on either side goes and comes from, in lanes of the sums.
    let borders = [-2, -1, width as isize, width as isize + 1]
        .map(|x| ((x + 2) as usize * C, (reflect_101(x, width) + 2) * C));
    for_each_short_band(parallel_min(), out, out_row, |first, band| {
        // The vertical sums with two mirrored pixels on each side, so the horizontal pass has no special
        // columns, and unused room after them so that vector loads can run past the end.
        let mut sums = vec![0u16; (width + 4 + SPARE) * C];
        band.write_rows(out_row, |k, dst| {
            let y = 2 * (first + k) as isize;
            // Rows 2 above to 2 below, mirrored only near the top and the bottom of the picture.
            let rows = if y >= 2 && (y as usize) + 2 < height {
                let first = &raw[(y as usize - 2) * row_len..][..5 * row_len];
                std::array::from_fn(|t| &first[t * row_len..][..row_len])
            } else {
                std::array::from_fn(|t| {
                    let row = reflect_101(y + t as isize - 2, height);
                    &raw[row * row_len..][..row_len]
                })
            };
            let sums_row = &mut sums[2 * C..][..row_len];
            let wide = simd::vertical(rows, sums_row);
            vertical(rows.map(|row| &row[wide..]), &mut sums_row[wide..]);
            for (to, from) in borders {
                for c in 0..C {
                    sums[to + c] = sums[from + c];
                }
            }
            vectored(&sums, dst, &horizontal::<C>)
        })
    })
}

/// `out = a + 4 b + 6 c + 4 d + e`, element by element.
#[inline]
fn vertical([a, b, c, d, e]: [&[u8]; 5], out: &mut [u16]) {
    let n = out.len();
    let (a, b, c, d, e) = (&a[..n], &b[..n], &c[..n], &d[..n], &e[..n]);
    for i in 0..n {
        out[i] = u16::from(a[i])
            + u16::from(e[i])
            + 4 * (u16::from(b[i]) + u16::from(d[i]))
            + 6 * u16::from(c[i]);
    }
}

/// Output pixel `x` is `[1 4 6 4 1]` over pixels `2x..2x + 5` of `sums`, rounded and divided by 256.
#[inline]
fn horizontal<'a, const C: usize>(sums: &[u16], out: OutBuf<'a>) -> &'a mut [u8] {
    let pixels = sums.as_chunks::<C>().0;
    let first = pixels.as_chunks::<2>().0;
    let middle = pixels[2..].as_chunks::<2>().0;
    let last = pixels[4..].as_chunks::<2>().0;
    out.fill_chunks::<C>(|x, o| {
        let (f, m, l) = (&first[x], &middle[x], &last[x]);
        for k in 0..C {
            let sum = f[0][k] + l[0][k] + 4 * (f[1][k] + m[1][k]) + 6 * m[0][k];
            o[k] = ((sum + 128) >> 8) as u8;
        }
    })
}

/// The input of the golden values of both pyramid tests: byte `i` is `(37 i^2 + 11 i + 5) mod 256`.
#[cfg(test)]
pub(super) fn golden_input<P: Pixel<Subpixel = u8>>(w: u32, h: u32) -> ImageBuffer<P, Vec<u8>> {
    let len = w as usize * h as usize * usize::from(P::CHANNEL_COUNT);
    let data = (0..len).map(|i| ((i * i * 37 + i * 11 + 5) % 256) as u8);
    ImageBuffer::from_raw(w, h, data.collect()).expect("the exact length")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::{GrayImage, Luma, LumaA, Rgb, RgbImage, Rgba};
    use rstest::rstest;

    /// `[1 4 6 4 1] / 16` in both directions at the kept positions, mirrored edges, in f64.
    fn reference(image: &GrayImage, x: i64, y: i64) -> f64 {
        // `cb|abc|ba`, applied until the index is inside.
        let mirror = |mut i: i64, len: i64| {
            while len > 1 && !(0..len).contains(&i) {
                i = if i < 0 { -i } else { 2 * (len - 1) - i };
            }
            if len == 1 { 0 } else { i as u32 }
        };
        let (w, h) = (i64::from(image.width()), i64::from(image.height()));
        let k = [1.0, 4.0, 6.0, 4.0, 1.0];
        let mut sum = 0.0;
        for (j, kj) in k.iter().enumerate() {
            for (i, ki) in k.iter().enumerate() {
                let px = mirror(x + i as i64 - 2, w);
                let py = mirror(y + j as i64 - 2, h);
                sum += kj * ki * f64::from(image.get_pixel(px, py).0[0]);
            }
        }
        sum / 256.0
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
    fn sizes_halve_rounding_up_and_values_follow_the_kernel(#[case] w: u32, #[case] h: u32) {
        let image = noise(w, h, 17);
        let small = pyr_down(&image);
        assert_eq!(small.dimensions(), (w.div_ceil(2), h.div_ceil(2)));
        for (x, y, p) in small.enumerate_pixels() {
            let want = reference(&image, i64::from(2 * x), i64::from(2 * y));
            // Halves round up, as in OpenCV's `(sum + 128) >> 8`.
            assert_eq!(f64::from(p.0[0]), (want + 0.5).floor(), "({x},{y})");
        }
    }

    /// A picture whose output is past the size where the portable bands are cut in stripes and not in a few
    /// large bands: spot-checked against the definition, edges and the middle.
    #[test]
    fn large_pictures_follow_the_kernel() {
        let image = noise(1030, 1100, 3);
        let small = pyr_down(&image);
        assert_eq!(small.dimensions(), (515, 550));
        for (x, y) in [(0, 0), (514, 549), (257, 275), (1, 548), (513, 2)] {
            let want = reference(&image, 2 * x, 2 * y);
            assert_eq!(
                f64::from(small.get_pixel(x as u32, y as u32).0[0]),
                (want + 0.5).floor()
            );
        }
    }

    /// Outputs of `cv::pyrDown` from OpenCV 5.1.0 on [`golden_input`].
    #[test]
    fn matches_opencv_golden_values() {
        assert_eq!(
            pyr_down(&golden_input::<Luma<u8>>(7, 6)).into_raw(),
            [96, 126, 159, 113, 144, 134, 137, 117, 177, 132, 132, 178]
        );
        assert_eq!(
            pyr_down(&golden_input::<Rgb<u8>>(6, 3)).into_raw(),
            [
                127, 125, 168, 115, 136, 185, 102, 103, 166, 153, 144, 158, 134, 137, 172, 103, 94,
                139
            ]
        );
        assert_eq!(
            pyr_down(&golden_input::<Luma<u8>>(1, 4)).into_raw(),
            [50, 119]
        );
        assert_eq!(
            pyr_down(&golden_input::<Rgba<u8>>(4, 2)).into_raw(),
            [126, 140, 180, 102, 124, 111, 196, 131]
        );
    }

    /// A row of vertical sums: all at the largest value (255 * 16), or a spread of values up to it.
    fn sums_row(len: usize, full: bool) -> Vec<u16> {
        let spread = (0..len).map(|i| (i * 2_654_435 % 4081) as u16);
        spread.map(|v| v.max(4080 * u16::from(full))).collect()
    }

    /// Output pixels per step of the SIMD pass for `channels` on this machine, `usize::MAX` if there is none.
    fn vector_step(channels: usize) -> usize {
        #[cfg(target_arch = "aarch64")]
        return if channels == 4 { 2 } else { 8 };
        #[cfg(target_arch = "x86_64")]
        return match (channels, is_x86_feature_detected!("avx2")) {
            (1, true) => 16,
            (4, true) => 8,
            _ => usize::MAX,
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        usize::MAX
    }

    /// The SIMD prefix plus the scalar rest must equal the scalar code alone, for every width around the
    /// vector steps and for the largest sums.
    fn simd_equals_scalar<const C: usize>(vectored_pass: simd::Horizontal) {
        for width in 1..90usize {
            for full in [false, true] {
                let out_w = width.div_ceil(2);
                let sums = sums_row((width + 4 + SPARE) * C, full);
                let scalar = filled(out_w * C, |buf| horizontal::<C>(&sums, buf));
                let tail_bytes = std::cell::Cell::new(0usize);
                let mixed = filled(out_w * C, |buf| {
                    vectored_pass(&sums, buf, &|rem_sums, rem_out| {
                        tail_bytes.set(rem_out.len());
                        horizontal::<C>(rem_sums, rem_out)
                    })
                });
                let done = out_w - tail_bytes.get() / C;
                assert!(done <= out_w);
                // Whole steps (none without a SIMD pass); NEON adds one overlapping step for the rest.
                let step = vector_step(C);
                let whole = out_w / step * step * usize::from(step < usize::MAX);
                let overlapped = usize::from(cfg!(target_arch = "aarch64") && out_w >= step);
                let want = whole + overlapped * (out_w - whole);
                assert_eq!(done, want, "{C}, width {width}");
                assert_eq!(mixed, scalar, "{C} channels, width {width}");
            }
        }
    }

    #[test]
    fn the_simd_pass_equals_the_scalar_pass() {
        simd_equals_scalar::<1>(simd::gray);
        simd_equals_scalar::<2>(simd::gray_alpha);
        simd_equals_scalar::<3>(simd::rgb);
        simd_equals_scalar::<4>(simd::rgba);
    }

    /// The SIMD vertical sums plus the scalar rest equal the scalar sums, for every length around the steps.
    #[test]
    fn the_simd_vertical_pass_equals_the_scalar_pass() {
        let data: Vec<u8> = (0..5 * 100)
            .map(|i| (i * i * 37 + i * 11 + 5) as u8)
            .collect();
        for len in (0..100).chain([1, 15, 16, 17, 31, 32, 33]) {
            let rows: [&[u8]; 5] = std::array::from_fn(|k| &data[k * 100..][..len]);
            let mut scalar = vec![0u16; len];
            vertical(rows, &mut scalar);
            let mut mixed = vec![0u16; len];
            let done = simd::vertical(rows, &mut mixed);
            assert!(done <= len, "{len}");
            vertical(rows.map(|row| &row[done..]), &mut mixed[done..]);
            assert_eq!(mixed, scalar, "length {len}");
        }
    }

    #[test]
    fn colour_channels_are_independent_and_flat_stays_flat() {
        let rgb = RgbImage::from_pixel(10, 8, Rgb([10, 200, 77]));
        let small = pyr_down(&rgb);
        assert!(small.pixels().all(|p| p.0 == [10, 200, 77]));
        let grey = noise(46, 10, 4);
        let want = pyr_down(&grey);
        let red = pyr_down(&RgbImage::from_fn(46, 10, |x, y| {
            Rgb([grey.get_pixel(x, y).0[0], 1, 2])
        }));
        assert!(
            red.enumerate_pixels()
                .all(|(x, y, p)| p.0 == [want.get_pixel(x, y).0[0], 1, 2])
        );
        let grey_alpha = pyr_down(&ImageBuffer::from_fn(46, 10, |x, y| {
            LumaA([3, grey.get_pixel(x, y).0[0]])
        }));
        assert!(
            grey_alpha
                .enumerate_pixels()
                .all(|(x, y, p)| p.0 == [3, want.get_pixel(x, y).0[0]])
        );
    }

    #[test]
    fn an_empty_picture_is_returned_unchanged() {
        let empty = GrayImage::new(0, 5);
        assert_eq!(pyr_down(&empty), empty);
        assert_eq!(
            pyr_down(&GrayImage::from_pixel(2, 2, Luma([9])))
                .get_pixel(0, 0)
                .0[0],
            9
        );
    }
}
