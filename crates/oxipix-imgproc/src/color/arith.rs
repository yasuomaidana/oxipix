//! Saturating per-element arithmetic on 8-bit buffers: `addWeighted` and `convertTo` with scale and shift.
//!
//! Both are single passes over the raw buffers that the compiler vectorises. Each works in 16-bit integers whenever
//! that gives the rounded `f32` result for every 8-bit input, and in `f32` otherwise: [`add_weighted`] for weights
//! that are multiples of a power of two, such as 0.5 or 1.5. On `aarch64` the `f32` loop of [`add_weighted`] is
//! written in NEON with the same rounding, byte for byte. With the `parallel` feature both split large pictures
//! into bands of rows on the worker pool.

#[cfg(target_arch = "aarch64")]
use super::arith_neon;
use crate::bands::{OutBuf, filled, for_each_band, for_each_short_band};
use image::{ImageBuffer, Pixel};

/// Output elements from which the integer loop of [`add_weighted`] is split among threads.
const THREADS_FROM: usize = 1 << 18;

/// Output elements from which [`convert_scale`] is split among threads; macOS raises it to its own floor. OpenCV
/// splits `convertTo` below [`THREADS_FROM`]: on four Linux arm64 cores a 256x256 RGB picture on one thread took
/// twice its time.
const SCALE_THREADS_FROM: usize = 1 << 17;

/// Output elements from which the `f32` loop of [`add_weighted`] is split among threads. It costs several times
/// what an integer kernel does, so threads pay off sooner.
const FLOAT_THREADS_FROM: usize = 1 << 17;

/// Fraction bits of the integer scale. The kernel drops the lowest 8 first, so it needs at least those, and slopes
/// of 256 and more have no integer form.
const SHIFTS: std::ops::RangeInclusive<u32> = 8..=15;

/// `round(x)` saturated to 0..=255, and 0 for a `NaN`. The cast saturates and turns a `NaN` into 0, so nothing is
/// clamped as `f32`; going through `i16` takes fewer vector instructions than clamping the floats.
#[inline]
fn narrow(x: f32) -> u8 {
    (x.round() as i16).clamp(0, 255) as u8
}

/// `alpha * x + beta`, rounded and saturated: the definition of [`convert_scale`].
#[inline]
fn float_scale(x: u8, alpha: f32, beta: f32) -> u8 {
    narrow(f32::from(x) * alpha + beta)
}

/// A buffer as long as the first of `inputs`, filled by `kernel` from the same range of every input.
///
/// Pictures of at least `threads_from` elements are cut into bands of whole rows of `row_len` elements that
/// run on the worker pool (`parallel` feature), so `kernel` must treat every element on its own.
///
/// # Panics
///
/// Panics when an input is shorter than the first one.
fn map_slices<const N: usize>(
    threads_from: usize,
    row_len: usize,
    inputs: [&[u8]; N],
    kernel: impl for<'b> Fn([&[u8]; N], OutBuf<'b>) -> &'b mut [u8] + Sync,
) -> Vec<u8> {
    let row_len = row_len.max(1);
    filled(inputs.first().map_or(0, |input| input.len()), |out| {
        for_each_band(threads_from, out, row_len, |first, band| {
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

/// `a * x + b * y + offset` shifted right by `shift`, saturated to 0..=255, with every sum within an `i16`.
#[derive(Clone, Copy, Debug)]
struct Dyadic {
    a: i16,
    b: i16,
    /// `gamma`, plus half of the last bit kept, so that the shift rounds to nearest.
    offset: i16,
    shift: u32,
}

impl Dyadic {
    /// The integer form of `alpha * x + beta * y + gamma`: `None` unless all three are integers over one power
    /// of two and no sum of 8-bit inputs leaves an `i16`. Such sums are exact in `f32` too, so the results are
    /// equal by construction.
    fn exact(alpha: f32, beta: f32, gamma: f32) -> Option<Self> {
        (0..i16::BITS - 1).find_map(|shift| {
            let scaled = [alpha, beta, gamma].map(|w| w * f32::from(1i16 << shift));
            let [a, b, gamma] = scaled;
            let half = (1i16 << shift) >> 1;
            let largest = 255.0 * (a.abs() + b.abs()) + gamma.abs() + f32::from(half);
            (scaled.iter().all(|w| w.fract() == 0.0) && largest <= f32::from(i16::MAX)).then(|| {
                Self {
                    a: a as i16,
                    b: b as i16,
                    offset: gamma as i16 + half,
                    shift,
                }
            })
        })
    }

    /// The result for one pair of values.
    #[inline(always)]
    fn apply(self, x: u8, y: u8) -> u8 {
        // Nothing wraps, by construction; the wrapping operations only drop the overflow checks.
        let sum = i16::from(x)
            .wrapping_mul(self.a)
            .wrapping_add(i16::from(y).wrapping_mul(self.b))
            .wrapping_add(self.offset);
        (sum >> self.shift).clamp(0, 255) as u8
    }
}

/// `alpha * a + beta * b + gamma` per element, saturated (`cv::addWeighted`), rounding halves away from zero;
/// `None` when the sizes differ.
#[must_use]
pub fn add_weighted<P>(
    a: &ImageBuffer<P, Vec<u8>>,
    b: &ImageBuffer<P, Vec<u8>>,
    weights: (f32, f32, f32),
) -> Option<ImageBuffer<P, Vec<u8>>>
where
    P: Pixel<Subpixel = u8>,
{
    if a.dimensions() != b.dimensions() {
        return None;
    }
    let row_len = a.width() as usize * usize::from(P::CHANNEL_COUNT);
    // A buffer may be longer than its picture.
    let len = row_len * a.height() as usize;
    let data = add_bytes(row_len, [&a.as_raw()[..len], &b.as_raw()[..len]], weights);
    ImageBuffer::from_raw(a.width(), a.height(), data)
}

/// The bytes of [`add_weighted`], in 16-bit integers when the weights have that form.
fn add_bytes(row_len: usize, inputs: [&[u8]; 2], (alpha, beta, gamma): (f32, f32, f32)) -> Vec<u8> {
    match Dyadic::exact(alpha, beta, gamma) {
        Some(fixed) => map_slices(THREADS_FROM, row_len, inputs, |[a, b], out| {
            out.zip_from(a, b, |x, y| fixed.apply(x, y))
        }),
        None => map_floats(row_len, inputs, (alpha, beta, gamma)),
    }
}

/// [`map_slices`] of two inputs for the `f32` loop: threaded from [`FLOAT_THREADS_FROM`] elements, in more bands.
fn map_floats(row_len: usize, [a, b]: [&[u8]; 2], weights: (f32, f32, f32)) -> Vec<u8> {
    let row_len = row_len.max(1);
    filled(a.len(), |out| {
        for_each_short_band(FLOAT_THREADS_FROM, out, row_len, |first, band| {
            let range = first * row_len..first * row_len + band.len();
            blend_floats(&a[range.clone()], &b[range], weights, band)
        })
    })
}

/// `x * alpha + y * beta + gamma` of every pair, rounded and saturated, written to `out`: in NEON where the
/// weights allow, which gives the same bytes. Without the addition when `gamma` is zero, which changes no result.
fn blend_floats<'a>(
    x: &[u8],
    y: &[u8],
    (alpha, beta, gamma): (f32, f32, f32),
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    let (plain, with_gamma) = (
        move |x: u8, y: u8| narrow(f32::from(x) * alpha + f32::from(y) * beta),
        move |x: u8, y: u8| narrow(f32::from(x) * alpha + f32::from(y) * beta + gamma),
    );
    #[cfg(target_arch = "aarch64")]
    if arith_neon::usable(alpha, beta, gamma) {
        let weights = (alpha, beta, gamma);
        return if gamma == 0.0 {
            arith_neon::blend::<false>(x, y, weights, out, plain)
        } else {
            arith_neon::blend::<true>(x, y, weights, out, with_gamma)
        };
    }
    if gamma == 0.0 {
        out.zip_from(x, y, plain)
    } else {
        out.zip_from(x, y, with_gamma)
    }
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
    map_slices(SCALE_THREADS_FROM, row_len, [input], |[band], out| {
        out.zip_from(band, band, |x, _| op(x))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use rstest::{fixture, rstest};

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

    /// The definition of [`add_weighted`], independent of the kernel that computes it.
    fn weighted(x: u8, y: u8, (alpha, beta, gamma): (f32, f32, f32)) -> u8 {
        (f32::from(x) * alpha + f32::from(y) * beta + gamma)
            .clamp(0.0, 255.0)
            .round() as u8
    }

    /// Two pictures that together hold every pair of 8-bit values once.
    #[fixture]
    fn every_pair() -> (GrayImage, GrayImage) {
        (
            GrayImage::from_fn(256, 256, |_, y| Luma([y as u8])),
            GrayImage::from_fn(256, 256, |x, _| Luma([x as u8])),
        )
    }

    /// [`add_weighted`] of the two pictures equals the definition at every pixel.
    fn assert_follows_definition((a, b): &(GrayImage, GrayImage), weights: (f32, f32, f32)) {
        let want: Vec<u8> = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| weighted(*x, *y, weights))
            .collect();
        assert_eq!(
            add_weighted(a, b, weights).unwrap().into_raw(),
            want,
            "{weights:?}"
        );
    }

    #[rstest]
    #[case::tutorial(0.5, 0.5, 0.0)]
    #[case::ties_with_offset(0.25, 0.75, 0.5)]
    #[case::sum(1.0, 1.0, 0.0)]
    #[case::unsharp(1.5, -0.5, 0.0)]
    #[case::difference(1.0, -1.0, 128.0)]
    #[case::constant(0.0, 0.0, 12.5)]
    #[case::finest_integer(1.0 / 128.0, 0.0, 0.0)]
    #[case::widest_integer(64.0, 64.0, 127.0)]
    #[case::too_wide(64.0, 64.0, 128.0)]
    #[case::not_dyadic(0.3, 0.7, 0.0)]
    #[case::not_dyadic_negative_zero(-0.3, -0.7, -0.0)]
    #[case::not_dyadic_saturating(900.0, 900.0, 0.0)]
    #[case::not_dyadic_offset(0.6, 0.4, -3.3)]
    #[case::huge(1.0e9, -1.0, 0.0)]
    #[case::too_large_for_fused_products(1.0e35, -1.0e35, 3.0)]
    #[case::tiny(1.0e-40, 3.0e-39, 0.4)]
    #[case::negative_gamma_ties(0.3, 0.7, -0.5)]
    #[case::not_a_number(f32::NAN, 1.0, 0.0)]
    #[case::infinite(1.0, 1.0, f32::INFINITY)]
    #[case::minus_infinity(1.0, f32::NEG_INFINITY, 0.0)]
    fn every_pair_of_values_follows_the_definition(
        every_pair: (GrayImage, GrayImage),
        #[case] alpha: f32,
        #[case] beta: f32,
        #[case] gamma: f32,
    ) {
        assert_follows_definition(&every_pair, (alpha, beta, gamma));
    }

    #[rstest]
    #[case::tutorial((0.5, 0.5, 0.0), true)]
    #[case::unsharp((1.5, -0.5, 0.0), true)]
    #[case::widest((64.0, 64.0, 127.0), true)]
    #[case::too_wide((64.0, 64.0, 128.0), false)]
    #[case::not_dyadic((0.3, 0.7, 0.0), false)]
    #[case::not_a_number((f32::NAN, 0.0, 0.0), false)]
    #[case::infinite((0.0, f32::INFINITY, 0.0), false)]
    fn dyadic_weights_have_a_sixteen_bit_form(
        #[case] (alpha, beta, gamma): (f32, f32, f32),
        #[case] has: bool,
    ) {
        assert_eq!(Dyadic::exact(alpha, beta, gamma).is_some(), has);
    }

    #[test]
    fn sixteen_bit_weights_are_exact_wherever_they_exist() {
        let (a, b) = every_pair();
        for weights in (-6..=6).flat_map(|a| {
            (-6..=6).map(move |b| (a as f32 * 0.375, b as f32 * 0.625, (a - b) as f32 * 20.25))
        }) {
            let fixed = Dyadic::exact(weights.0, weights.1, weights.2).unwrap();
            for (x, y) in a.iter().zip(b.iter()) {
                assert_eq!(
                    fixed.apply(*x, *y),
                    weighted(*x, *y, weights),
                    "{weights:?} {x} {y}"
                );
            }
        }
    }

    /// Every pair of values, for weights from a small generator: signs, magnitudes from 1e-3 to 1e3, and gammas
    /// with and without a fraction. A different rounding anywhere in the `f32` sum would show on some pair.
    #[rstest]
    fn many_weights_follow_the_definition_on_every_pair(every_pair: (GrayImage, GrayImage)) {
        let mut state = 0x9E37_79B9_u32;
        let mut next = move || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            f32::from_bits(0x3F80_0000 | (state >> 9)) - 1.0
        };
        for _ in 0..60 {
            let mut weight =
                |scale: f32| (next() - 0.5) * scale * 10f32.powi((next() * 6.0) as i32 - 3);
            let weights = (
                weight(2.0),
                weight(2.0),
                weight(300.0) * (next() * 2.0).floor(),
            );
            assert_follows_definition(&every_pair, weights);
        }
    }

    /// Pictures on both sides of [`SCALE_THREADS_FROM`], whose bands run on the pool from there on.
    #[rstest]
    #[case::below(211, 207)]
    #[case::at(256, 512)]
    #[case::small_square(256, 256)]
    fn scaling_around_the_thread_threshold_follows_the_definition(
        #[case] width: u32,
        #[case] height: u32,
        #[values(1.3, -0.7)] alpha: f32,
    ) {
        let image = RgbImage::from_fn(width, height, |x, y| {
            Rgb([x as u8, y as u8, (x * 7 + y * 13) as u8])
        });
        let want: Vec<u8> = image.iter().map(|&x| float_scale(x, alpha, 40.0)).collect();
        assert_eq!(convert_scale(&image, alpha, 40.0).into_raw(), want);
    }

    #[rstest]
    #[case(0.5, 0.5)]
    #[case(0.3, 0.7)]
    fn adding_in_bands_equals_one_thread(#[case] alpha: f32, #[case] beta: f32) {
        let (a, b) = (noise(301, 47, 5), noise(301, 47, 6));
        for gamma in [0.0, 1.0] {
            let want: Vec<u8> = a
                .iter()
                .zip(b.iter())
                .map(|(x, y)| weighted(*x, *y, (alpha, beta, gamma)))
                .collect();
            let banded = with_min_elements(0, || add_weighted(&a, &b, (alpha, beta, gamma)));
            assert_eq!(banded.unwrap().into_raw(), want);
        }
    }

    #[test]
    fn bytes_past_the_last_pixel_are_left_out() {
        let long = GrayImage::from_raw(2, 1, vec![10, 20, 99]).unwrap();
        let short = GrayImage::from_raw(2, 1, vec![30, 40]).unwrap();
        for (a, b) in [(&long, &short), (&short, &long)] {
            let sum = add_weighted(a, b, (1.0, 1.0, 0.0)).unwrap();
            assert_eq!(sum.into_raw(), [40, 60]);
        }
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

    #[rstest]
    #[case(1.3, 40.0)]
    #[case(-0.7, 210.0)]
    #[case(1.3, -90.0)]
    #[case(0.39, -10.0)]
    fn scaling_in_bands_equals_one_thread(#[case] alpha: f32, #[case] beta: f32) {
        let image = noise(301, 47, 5);
        let want: Vec<u8> = image.iter().map(|x| float_scale(*x, alpha, beta)).collect();
        let banded = with_min_elements(0, || convert_scale(&image, alpha, beta));
        assert_eq!(banded.into_raw(), want);
    }

    #[rstest]
    #[case(64 * 40, 64)]
    #[case(64 * 40 + 7, 64)]
    #[case(5, 64)]
    #[case(0, 0)]
    fn every_band_reads_its_own_slice_of_every_input(#[case] len: usize, #[case] row_len: usize) {
        let first: Vec<u8> = (0..len).map(|i| (i % 251) as u8).collect();
        let second: Vec<u8> = (0..len).map(|i| (i % 7) as u8).collect();
        let sum = with_min_elements(0, || {
            map_slices(THREADS_FROM, row_len, [&first, &second], |[a, b], out| {
                out.zip_from(a, b, u8::wrapping_add)
            })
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
