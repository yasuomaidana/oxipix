//! Saturating per-element arithmetic on 8-bit buffers: `addWeighted` and `convertTo` with scale and shift.
//!
//! Both are single passes over the raw buffers that the compiler vectorises. [`convert_scale`] works in 16-bit
//! integers whenever that gives the rounded `f32` result for every 8-bit input, and in `f32` otherwise. With the
//! `parallel` feature it splits large pictures into bands of rows on the worker pool.

use crate::bands::{OutBuf, filled, for_each_short_band};
use image::{ImageBuffer, Pixel};

/// Output elements from which [`map_slices`] splits its work among threads.
const THREADS_FROM: usize = 1 << 18;

/// Fraction bits of the integer scale. The kernel drops the lowest 8 first, so it needs at least those, and slopes
/// of 256 and more have no integer form.
const SHIFTS: std::ops::RangeInclusive<u32> = 8..=15;

/// `round(x)` saturated to 0..=255.
#[inline]
fn narrow(x: f32) -> u8 {
    x.clamp(0.0, 255.0).round() as u8
}

/// `alpha * x + beta`, rounded and saturated: the definition of [`convert_scale`].
#[inline]
fn float_scale(x: u8, alpha: f32, beta: f32) -> u8 {
    narrow(f32::from(x) * alpha + beta)
}

/// A buffer as long as the first of `inputs`, filled by `kernel` from the same range of every input.
///
/// Pictures of at least [`THREADS_FROM`] elements are cut into bands of whole rows of `row_len` elements that
/// run on the worker pool (`parallel` feature), so `kernel` must treat every element on its own.
///
/// # Panics
///
/// Panics when an input is shorter than the first one.
fn map_slices<const N: usize>(
    row_len: usize,
    inputs: [&[u8]; N],
    kernel: impl for<'b> Fn([&[u8]; N], OutBuf<'b>) -> &'b mut [u8] + Sync,
) -> Vec<u8> {
    let row_len = row_len.max(1);
    filled(inputs.first().map_or(0, |input| input.len()), |out| {
        for_each_short_band(THREADS_FROM, out, row_len, |first, band| {
            let range = first * row_len..first * row_len + band.len();
            kernel(inputs.map(|input| &input[range.clone()]), band)
        })
    })
}

/// `alpha * x + beta` in integers: `(offset + x * mul) >> shift`, or `(offset - x * mul) >> shift` when `alpha`
/// is negative (`falling`), saturated to 0..=255.
#[derive(Clone, Copy, Debug)]
struct Fixed {
    mul: u16,
    offset: i32,
    shift: u32,
    falling: bool,
}

impl Fixed {
    /// Parameters equal to [`float_scale`] on all 256 inputs; `None` when there are none, as for a `NaN`, a very
    /// steep slope, or ties that `f32` rounds differently from one input to the next.
    fn exact(alpha: f32, beta: f32) -> Option<Self> {
        let slope = f64::from(alpha.abs());
        let shift = SHIFTS
            .rev()
            .find(|&s| slope * f64::from(1u32 << s) <= f64::from(u16::MAX))?;
        let scaled = slope * f64::from(1u32 << shift);
        let want: [u8; 256] = std::array::from_fn(|x| float_scale(x as u8, alpha, beta));
        [scaled.floor(), scaled.ceil()]
            .into_iter()
            .find_map(|mul| Self::with_offset(mul as u16, shift, alpha < 0.0, &want))
    }

    /// The parameters with this multiplier that give `want`, if an offset does.
    fn with_offset(mul: u16, shift: u32, falling: bool, want: &[u8; 256]) -> Option<Self> {
        // Every output above 0 bounds the offset from below, every output below 255 from above.
        let (mut low, mut high) = (i64::from(i32::MIN), i64::from(i32::MAX));
        for (x, &value) in (0i64..).zip(want) {
            let term = x * i64::from(mul) * if falling { -1 } else { 1 };
            let value = i64::from(value);
            if value > 0 {
                low = low.max((value << shift) - term);
            }
            if value < 255 {
                high = high.min(((value + 1) << shift) - 1 - term);
            }
        }
        if low > high {
            return None;
        }
        // The smallest offset in the interval, so that its upper bytes fit a `u16`.
        let fixed = Self {
            mul,
            offset: i32::try_from(0.clamp(low, high)).ok()?,
            shift,
            falling,
        };
        (0u8..=255)
            .zip(want)
            .all(|(x, &value)| value == fixed.apply(x))
            .then_some(fixed)
    }

    /// The result for one value: `(offset ± x * mul) >> shift` computed in 16 bits, from the two bytes of `mul` and
    /// of `offset`, which gives the same floor. Sixteen lanes of it cost about half of the same sum in 32 bits.
    ///
    /// Where the loop runs, `falling`, and for the common case `shift` and the sign of `offset`, are constants, so
    /// that the loop vectorises and unused steps drop out.
    #[inline(always)]
    fn apply(self, x: u8) -> u8 {
        let x = u16::from(x);
        let (low, high) = (self.mul & 0xFF, self.mul >> 8);
        let fraction = (self.offset & 0xFF) as u16;
        let whole = self.offset >> 8;
        let saturated = |v: i32| v.clamp(0, i32::from(u16::MAX)) as u16;
        // No product or carry overflows: 255 * 255 + 255 is below 65536.
        let sum = if self.falling {
            // The carry is rounded up, because it is subtracted.
            let carry = x.wrapping_mul(low).wrapping_add(0xFF - fraction) >> 8;
            saturated(whole).saturating_sub(x.wrapping_mul(high).wrapping_add(carry))
        } else {
            let carry = x.wrapping_mul(low).wrapping_add(fraction) >> 8;
            x.wrapping_mul(high)
                .wrapping_add(carry)
                .saturating_add(saturated(whole))
                .saturating_sub(saturated(-whole))
        };
        (sum >> (self.shift - 8)).min(255) as u8
    }
}

/// `alpha * a + beta * b + gamma` per element, saturated (`cv::addWeighted`); `None` when the sizes differ.
#[must_use]
pub fn add_weighted<P>(
    a: &ImageBuffer<P, Vec<u8>>,
    b: &ImageBuffer<P, Vec<u8>>,
    (alpha, beta, gamma): (f32, f32, f32),
) -> Option<ImageBuffer<P, Vec<u8>>>
where
    P: Pixel<Subpixel = u8>,
{
    if a.dimensions() != b.dimensions() {
        return None;
    }
    let data = a
        .as_raw()
        .iter()
        .zip(b.as_raw())
        .map(|(x, y)| narrow(f32::from(*x) * alpha + f32::from(*y) * beta + gamma))
        .collect();
    ImageBuffer::from_raw(a.width(), a.height(), data)
}

/// `alpha * x + beta` per element, saturated (`Mat::convertTo(dst, -1, alpha, beta)`), rounding halves away from
/// zero.
#[must_use]
pub fn convert_scale<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    alpha: f32,
    beta: f32,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let row_len = image.width() as usize * usize::from(P::CHANNEL_COUNT);
    let data = scale_bytes(row_len, image.as_raw(), alpha, beta);
    ImageBuffer::from_raw(image.width(), image.height(), data)
        .expect("same length as the input buffer")
}

/// The bytes of [`convert_scale`], in integers when they give the same results as `f32`.
fn scale_bytes(row_len: usize, raw: &[u8], alpha: f32, beta: f32) -> Vec<u8> {
    match Fixed::exact(alpha, beta) {
        Some(fixed) if fixed.falling => map_each(row_len, raw, move |x| {
            Fixed {
                falling: true,
                ..fixed
            }
            .apply(x)
        }),
        // Brightening with a slope below 2, the common case, with everything that allows it made constant.
        Some(fixed) if fixed.shift == 15 && fixed.offset >= 0 => map_each(row_len, raw, move |x| {
            Fixed {
                falling: false,
                shift: 15,
                offset: fixed.offset.max(0),
                ..fixed
            }
            .apply(x)
        }),
        Some(fixed) => map_each(row_len, raw, move |x| {
            Fixed {
                falling: false,
                ..fixed
            }
            .apply(x)
        }),
        None => map_each(row_len, raw, move |x| float_scale(x, alpha, beta)),
    }
}

/// [`map_slices`] of one input, element by element.
fn map_each(row_len: usize, input: &[u8], op: impl Fn(u8) -> u8 + Copy + Sync) -> Vec<u8> {
    map_slices(row_len, [input], |[band], out| {
        out.zip_from(band, band, |x, _| op(x))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use rstest::rstest;

    #[rstest]
    #[case(0.5, 0.5, 0.0)]
    #[case(1.0, 1.0, 0.0)]
    #[case(0.3, 0.9, 20.0)]
    #[case(-1.0, 2.0, 7.5)]
    fn add_weighted_follows_the_formula(#[case] alpha: f32, #[case] beta: f32, #[case] gamma: f32) {
        let (a, b) = (noise(19, 7, 1), noise(19, 7, 2));
        let sum = add_weighted(&a, &b, (alpha, beta, gamma)).unwrap();
        for ((x, y), z) in a.iter().zip(b.iter()).zip(sum.iter()) {
            let want = (f64::from(*x) * f64::from(alpha)
                + f64::from(*y) * f64::from(beta)
                + f64::from(gamma))
            .clamp(0.0, 255.0);
            assert!((f64::from(*z) - want).abs() <= 0.51, "{z} vs {want}");
        }
    }

    #[test]
    fn different_sizes_have_no_sum() {
        assert!(add_weighted(&noise(4, 4, 1), &noise(4, 5, 1), (1.0, 1.0, 0.0)).is_none());
    }

    /// Every 8-bit value once.
    fn ramp() -> GrayImage {
        GrayImage::from_raw(256, 1, (0..=255).collect()).unwrap()
    }

    #[rstest]
    #[case::tutorial(1.3, 40.0)]
    #[case::identity(1.0, 0.0)]
    #[case::ties(0.5, 0.0)]
    #[case::darker(1.0, -50.0)]
    #[case::inverted(-1.0, 255.0)]
    #[case::negative_ties(-0.5, 100.0)]
    #[case::constant(0.0, 12.5)]
    #[case::steep(37.25, -2000.0)]
    #[case::steepest_integer(255.99, -9000.0)]
    #[case::steepest_falling(-255.99, 16000.0)]
    #[case::first_without(256.0, -9000.0)]
    #[case::brighten(1.999, 0.0)]
    #[case::darken(1.3, -90.0)]
    #[case::half_darker(0.5, -20.0)]
    #[case::steepest(65535.0, -1.0)]
    #[case::too_steep(100_000.0, 0.0)]
    #[case::no_integer_form(0.39, -10.0)]
    #[case::far_offset(1.0, 1.0e12)]
    #[case::far_below(-2.0, -1.0e12)]
    #[case::not_a_number(f32::NAN, 1.0)]
    #[case::infinite(1.0, f32::INFINITY)]
    fn scaling_equals_the_rounded_float_formula(#[case] alpha: f32, #[case] beta: f32) {
        let want: Vec<u8> = ramp()
            .iter()
            .map(|x| float_scale(*x, alpha, beta))
            .collect();
        assert_eq!(convert_scale(&ramp(), alpha, beta).into_raw(), want);
    }

    #[test]
    fn integer_parameters_are_exact_wherever_they_exist() {
        let mut integer = 0;
        for a in -60i32..=60 {
            for b in -12..=12 {
                // Slopes up to about 270, so that every number of fraction bits occurs.
                let steepness = (1u32 << (a.unsigned_abs() % 7)) as f32;
                let (alpha, beta) = (a as f32 * 0.07 * steepness, b as f32 * 22.5);
                let Some(fixed) = Fixed::exact(alpha, beta) else {
                    continue;
                };
                integer += 1;
                for x in 0..=255 {
                    assert_eq!(
                        fixed.apply(x),
                        float_scale(x, alpha, beta),
                        "{alpha} {beta} {x}"
                    );
                }
            }
        }
        // Nearly every pair must take the integer path, or the kernel is not faster.
        assert!(integer > 121 * 25 * 95 / 100, "{integer}");
    }

    #[test]
    fn the_tutorial_scale_has_an_integer_form() {
        assert!(Fixed::exact(1.3, 40.0).is_some());
        assert!(Fixed::exact(0.39, -10.0).is_none());
        assert!(Fixed::exact(255.99, -9000.0).is_some());
        assert!(Fixed::exact(256.0, 0.0).is_none());
        assert!(Fixed::exact(f32::NAN, 0.0).is_none());
    }

    /// Large enough to be split among threads when `parallel` is on.
    #[rstest]
    #[case(1.3, 40.0)]
    #[case(-0.7, 210.0)]
    #[case(1.3, -90.0)]
    #[case(0.39, -10.0)]
    fn a_large_picture_is_scaled_like_every_value_on_its_own(
        #[case] alpha: f32,
        #[case] beta: f32,
    ) {
        let image = noise(601, 450, 5);
        assert!(image.len() > THREADS_FROM);
        let want: Vec<u8> = image.iter().map(|x| float_scale(*x, alpha, beta)).collect();
        assert_eq!(convert_scale(&image, alpha, beta).into_raw(), want);
    }

    #[rstest]
    #[case(THREADS_FROM + 64 * 40, 64)]
    #[case(THREADS_FROM + 7, 64)]
    #[case(5, 64)]
    #[case(0, 0)]
    fn every_band_reads_its_own_slice_of_every_input(#[case] len: usize, #[case] row_len: usize) {
        let first: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let second: Vec<u8> = (0..len).map(|i| (i % 7) as u8).collect();
        let sum = map_slices(row_len, [&first, &second], |[a, b], out| {
            out.zip_from(a, b, u8::wrapping_add)
        });
        let want: Vec<u8> = first
            .iter()
            .zip(&second)
            .map(|(a, b)| a.wrapping_add(*b))
            .collect();
        assert_eq!(sum, want);
    }

    #[test]
    fn scaling_saturates_and_keeps_channels_together() {
        let image = RgbImage::from_pixel(3, 2, Rgb([10, 100, 200]));
        assert_eq!(
            convert_scale(&image, 1.3, 40.0).get_pixel(1, 1).0,
            [53, 170, 255]
        );
        let dark = GrayImage::from_pixel(2, 2, Luma([30]));
        assert_eq!(convert_scale(&dark, 1.0, -50.0).get_pixel(0, 0).0[0], 0);
    }
}
