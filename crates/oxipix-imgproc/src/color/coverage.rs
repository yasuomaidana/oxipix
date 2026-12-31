//! How much of each channel of a picture is used: the mean of the channel, weighted by alpha, and the number of pixels
//! above a threshold, over the whole picture or over the set pixels of a mask.
//!
//! The channels are measured as they are passed, without any conversion between colour spaces. The results are exact
//! integers, the same on every platform; [`ChannelCoverage::mean`] and [`ChannelCoverage::mean_ppm`] make a fraction of
//! full scale of them.
//!
//! ```
//! use image::{GrayImage, Luma, Rgba, RgbaImage};
//! use oxipix_imgproc::coverage::{Samples, coverage, coverage_samples};
//!
//! // Half-transparent red, measured in the left half of the picture.
//! let picture = RgbaImage::from_pixel(10, 10, Rgba([255, 0, 0, 128]));
//! let mask = GrayImage::from_fn(10, 10, |x, _| Luma([u8::from(x < 5)]));
//! let report = coverage(&picture, Some(&mask), 100)?;
//! assert_eq!(report.pixels, 50);
//! assert_eq!(report.channels[0].mean_ppm(), 501_961);
//! assert_eq!((report.channels[0].above, report.channels[1].above), (50, 0));
//! assert_eq!(report.alpha.map(|alpha| alpha.sum), Some(50 * 128));
//!
//! // Four channels without alpha, 16 bits each: `image` has no pixel type for them.
//! let samples = [65_535u16, 0, 0, 13_107].repeat(100);
//! let report = coverage_samples(Samples::new(&samples, (10, 10), 4), None, 0)?;
//! assert_eq!(report.channels.len(), 4);
//! assert_eq!(report.channels[3].mean_ppm(), 200_000);
//! # Ok::<(), oxipix_imgproc::coverage::CoverageError>(())
//! ```

use crate::rows::map_row_bands;
use image::{GrayImage, ImageBuffer, PixelWithColorType};
use std::fmt;

/// A channel value that can be measured: `u8` or `u16`. Full scale is the largest value of the type.
pub trait Sample: private::Kernel {}

impl Sample for u8 {}
impl Sample for u16 {}

mod private {
    use super::{CoverageError, CoverageReport, GrayImage, Samples, measure};

    /// The measurement of one sample type. Its methods are not generic, so they are compiled in this crate and not in
    /// the one that calls it.
    pub trait Kernel: Copy + Default + PartialEq + Into<u32> + Sync {
        /// Full scale.
        const FULL: Self;

        fn measured(
            image: &Samples<'_, Self>,
            mask: Option<&GrayImage>,
            threshold: Self,
        ) -> Result<CoverageReport, CoverageError>;
    }

    macro_rules! kernel {
        ($sample:ty) => {
            impl Kernel for $sample {
                const FULL: Self = Self::MAX;

                fn measured(
                    image: &Samples<'_, Self>,
                    mask: Option<&GrayImage>,
                    threshold: Self,
                ) -> Result<CoverageReport, CoverageError> {
                    measure(image, mask, threshold)
                }
            }
        };
    }

    kernel!(u8);
    kernel!(u16);
}

/// A picture as a slice of interleaved samples, row by row without padding, for [`coverage_samples`].
#[derive(Clone, Copy, Debug)]
pub struct Samples<'a, S> {
    data: &'a [S],
    size: (u32, u32),
    channels: u8,
    alpha: bool,
}

impl<'a, S: Sample> Samples<'a, S> {
    /// A picture of `size` (width, height) with `channels` channels, none of which is alpha. [`coverage_samples`]
    /// checks that the numbers fit together.
    #[must_use]
    pub fn new(data: &'a [S], size: (u32, u32), channels: u8) -> Self {
        Self {
            data,
            size,
            channels,
            alpha: false,
        }
    }

    /// The same picture, whose last channel is alpha.
    #[must_use]
    pub fn with_alpha(self) -> Self {
        Self {
            alpha: true,
            ..self
        }
    }
}

impl<S> Samples<'_, S> {
    /// Checks the number of channels, the number of samples and the size of the mask, in this order.
    fn check(&self, mask: Option<&GrayImage>) -> Result<(), CoverageError> {
        let (channels, alpha) = (self.channels, self.alpha);
        if !(1 + u8::from(alpha)..=4).contains(&channels) {
            return Err(CoverageError::ChannelCount { channels, alpha });
        }
        let expected = u128::from(self.size.0) * u128::from(self.size.1) * u128::from(channels);
        let actual = self.data.len();
        if expected != actual as u128 {
            return Err(CoverageError::SampleCount { expected, actual });
        }
        match mask.map(GrayImage::dimensions) {
            Some(mask) if mask != self.size => Err(CoverageError::MaskSize {
                image: self.size,
                mask,
            }),
            _ => Ok(()),
        }
    }
}

/// What [`coverage`] measured.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct CoverageReport {
    /// Number of pixels measured: those of the picture, or the set ones of the mask.
    pub pixels: u64,
    /// The colour channels in the order of the picture, without alpha.
    pub channels: Vec<ChannelCoverage>,
    /// The alpha channel, when the picture has one.
    pub alpha: Option<ChannelCoverage>,
}

/// The coverage of one channel, in exact integers. `F` is full scale: 255 or 65,535.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChannelCoverage {
    /// Sum of value times alpha over the measured pixels, with an alpha of `F` where the picture has none. For the
    /// alpha channel itself, the sum of its values.
    ///
    /// It cannot overflow: a pixel adds less than 2^32, and there are fewer than 2^64 pixels.
    pub sum: u128,
    /// What `sum` would be with full scale everywhere: the number of measured pixels times `F * F`, or times `F` for
    /// the alpha channel.
    pub full: u128,
    /// Number of measured pixels whose value, weighted by alpha, is above the threshold:
    /// `value * alpha > threshold * F`. For the alpha channel, `alpha > threshold`.
    pub above: u64,
}

impl ChannelCoverage {
    /// The mean as a fraction of full scale, from 0 to 1; 0 when no pixel was measured.
    #[must_use]
    pub fn mean(&self) -> f64 {
        if self.full == 0 {
            return 0.0;
        }
        self.sum as f64 / self.full as f64
    }

    /// The mean in parts per million of full scale, computed in integers and rounded half up; 0 when no pixel was
    /// measured.
    #[must_use]
    pub fn mean_ppm(&self) -> u32 {
        let twice = 2_000_000 * self.sum + self.full;
        twice.checked_div(2 * self.full).unwrap_or(0) as u32
    }
}

/// Why [`coverage`] or [`coverage_samples`] refused to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoverageError {
    /// A picture has 1 to 4 channels, and at least 2 when one of them is alpha.
    ChannelCount {
        /// Number of channels, alpha included.
        channels: u8,
        /// Whether one of them is alpha.
        alpha: bool,
    },
    /// The slice does not have width times height times channels samples.
    SampleCount {
        /// Samples of a picture of this size.
        expected: u128,
        /// Samples in the slice.
        actual: usize,
    },
    /// The mask has another size than the picture.
    MaskSize {
        /// Width and height of the picture.
        image: (u32, u32),
        /// Width and height of the mask.
        mask: (u32, u32),
    },
}

impl fmt::Display for CoverageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ChannelCount { channels, alpha } => {
                let least = 1 + u8::from(*alpha);
                write!(f, "{channels} channels, but {least} to 4 can be measured")
            }
            Self::SampleCount { expected, actual } => {
                write!(f, "the picture needs {expected} samples, not {actual}")
            }
            Self::MaskSize { image, mask } => write!(
                f,
                "the mask is {}x{}, the picture {}x{}",
                mask.0, mask.1, image.0, image.1
            ),
        }
    }
}

impl std::error::Error for CoverageError {}

/// Measures each channel of `image`: the sum of its values weighted by alpha, from which the mean follows, and the
/// number of pixels whose weighted value is above `threshold`.
///
/// With a `mask`, only the pixels where it is not zero are measured. `threshold` is in the scale of the picture; a
/// value `t` for 8 bits is `257 * t` for the same picture in 16 bits. The channels are not converted: the last channel
/// of an `LumaA` or `Rgba` picture is taken for alpha whatever the caller stored there. Pictures with another meaning
/// of the channels go to [`coverage_samples`].
///
/// A picture without pixels, or a mask with none set, gives a report of zeros.
///
/// OpenCV has no single counterpart: `cv::mean` takes a mask but no alpha and returns `f64`, and `cv::countNonZero`
/// counts one channel at a time.
///
/// # Errors
///
/// [`CoverageError::MaskSize`] when the mask has another size than the picture.
pub fn coverage<P>(
    image: &ImageBuffer<P, Vec<P::Subpixel>>,
    mask: Option<&GrayImage>,
    threshold: P::Subpixel,
) -> Result<CoverageReport, CoverageError>
where
    P: PixelWithColorType,
    P::Subpixel: Sample,
{
    let channels = usize::from(P::CHANNEL_COUNT);
    // The buffer of an `ImageBuffer` may be longer than the picture.
    let len = image.width() as usize * image.height() as usize * channels;
    let samples = Samples {
        data: &image.as_raw()[..len],
        size: image.dimensions(),
        channels: P::CHANNEL_COUNT,
        // `PixelWithColorType` is sealed: `Luma`, `LumaA`, `Rgb` and `Rgba`.
        alpha: channels.is_multiple_of(2),
    };
    coverage_samples(samples, mask, threshold)
}

/// [`coverage`] of a slice of samples, for pictures that `image` has no pixel type for, such as four channels without
/// alpha.
///
/// # Errors
///
/// [`CoverageError`] when the number of channels is not supported, or the slice or the mask does not have the size of
/// the picture.
pub fn coverage_samples<S: Sample>(
    image: Samples<'_, S>,
    mask: Option<&GrayImage>,
    threshold: S,
) -> Result<CoverageReport, CoverageError> {
    S::measured(&image, mask, threshold)
}

fn measure<T: private::Kernel>(
    image: &Samples<'_, T>,
    mask: Option<&GrayImage>,
    threshold: T,
) -> Result<CoverageReport, CoverageError> {
    image.check(mask)?;
    let mask = mask.map(|mask| mask.as_raw().as_slice());
    let tally = match image.channels {
        1 => tally_picture::<T, 1>(image, mask, threshold),
        2 => tally_picture::<T, 2>(image, mask, threshold),
        3 => tally_picture::<T, 3>(image, mask, threshold),
        _ => tally_picture::<T, 4>(image, mask, threshold),
    };
    Ok(tally.report(usize::from(image.channels), image.alpha, T::FULL.into()))
}

/// Pixels taken at a time: their weights stay in the first level cache, and 32-bit sums cannot overflow.
const BLOCK: usize = 1024;

/// What a part of a picture adds up to. The sums are of value times weight for every channel, alpha included, whose
/// weight is full scale.
#[derive(Clone, Copy, Default)]
struct Tally {
    pixels: u64,
    sums: [u128; 4],
    above: [u64; 4],
}

impl Tally {
    fn join(mut self, other: &Self) -> Self {
        self.pixels += other.pixels;
        for channel in 0..4 {
            self.sums[channel] += other.sums[channel];
            self.above[channel] += other.above[channel];
        }
        self
    }

    fn report(&self, channels: usize, alpha: bool, scale: u32) -> CoverageReport {
        let scale = u128::from(scale);
        let full = u128::from(self.pixels) * scale;
        let colours = channels - usize::from(alpha);
        let colour = |channel: usize| ChannelCoverage {
            sum: self.sums[channel],
            full: full * scale,
            above: self.above[channel],
        };
        CoverageReport {
            pixels: self.pixels,
            channels: (0..colours).map(colour).collect(),
            alpha: alpha.then(|| ChannelCoverage {
                sum: self.sums[colours] / scale,
                full,
                above: self.above[colours],
            }),
        }
    }
}

fn tally_picture<T: private::Kernel, const C: usize>(
    image: &Samples<'_, T>,
    mask: Option<&[u8]>,
    threshold: T,
) -> Tally {
    let (width, height) = (image.size.0 as usize, image.size.1 as usize);
    let pixels = image.data.as_chunks::<C>().0;
    let bands = map_row_bands(0..height, width * C, |rows| {
        let band = rows.start * width..rows.end * width;
        let mask = mask.map(|mask| &mask[band.clone()]);
        tally_pixels(&pixels[band], mask, image.alpha, threshold)
    });
    bands.iter().fold(Tally::default(), Tally::join)
}

/// Gives each pixel one weight (its alpha or full scale, 0 where the mask is 0) and then takes one channel at a time:
/// a loop with one sum and one count, which compiles to vector code for any number of channels.
fn tally_pixels<T: private::Kernel, const C: usize>(
    pixels: &[[T; C]],
    mask: Option<&[u8]>,
    alpha: bool,
    threshold: T,
) -> Tally {
    let (threshold, full): (u32, u32) = (threshold.into(), T::FULL.into());
    let limit = threshold * full;
    let mut tally = Tally::default();
    let mut selected = [T::FULL; BLOCK];
    let mut weights = [T::FULL; BLOCK];
    for (index, block) in pixels.chunks(BLOCK).enumerate() {
        tally.pixels += match mask {
            Some(mask) => select(&mut selected, &mask[index * BLOCK..][..block.len()]),
            None => block.len() as u64,
        };
        if alpha {
            weigh(&mut weights, &selected, block);
        }
        for channel in 0..C {
            let colour = alpha && channel + 1 < C;
            let weights = if colour { &weights } else { &selected };
            let (sum, above) = tally_channel(block, channel, weights, limit);
            tally.sums[channel] += u128::from(sum);
            tally.above[channel] += u64::from(above);
        }
    }
    tally
}

/// Writes full scale where `mask` is set and 0 elsewhere, and returns the number of set pixels.
fn select<T: private::Kernel>(selected: &mut [T; BLOCK], mask: &[u8]) -> u64 {
    let mut count = 0u32;
    for (selected, value) in selected.iter_mut().zip(mask) {
        *selected = if *value == 0 { T::default() } else { T::FULL };
        count += u32::from(*value != 0);
    }
    u64::from(count)
}

/// Writes the alpha of the selected pixels and 0 for the others.
fn weigh<T: private::Kernel, const C: usize>(
    weights: &mut [T; BLOCK],
    selected: &[T; BLOCK],
    block: &[[T; C]],
) {
    for ((weight, selected), pixel) in weights.iter_mut().zip(selected).zip(block) {
        let set = *selected == T::FULL;
        *weight = if set { pixel[C - 1] } else { T::default() };
    }
}

/// Sum of value times weight in one channel of at most [`BLOCK`] pixels, and the number of products above `limit`. The
/// halves of the products are added apart, so that 16-bit samples too need no lanes wider than 32 bits.
fn tally_channel<T: private::Kernel, const C: usize>(
    block: &[[T; C]],
    channel: usize,
    weights: &[T; BLOCK],
    limit: u32,
) -> (u64, u32) {
    let (mut low, mut high, mut above) = (0u32, 0u32, 0u32);
    for (pixel, weight) in block.iter().zip(weights) {
        let (value, weight): (u32, u32) = (pixel[channel].into(), (*weight).into());
        let product = value * weight;
        low += product & 0xFFFF;
        high += product >> 16;
        above += u32::from(product > limit);
    }
    (u64::from(low) + (u64::from(high) << 16), above)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use rstest::rstest;

    /// Noise in every channel and a mask, both a little wider than a block.
    fn fixture(channels: u8) -> (Vec<u8>, GrayImage) {
        let samples = noise(1031 * u32::from(channels), 7, 5).into_raw();
        let mut mask = noise(1031, 7, 9);
        mask.iter_mut().for_each(|value| *value &= 3);
        (samples, mask)
    }

    /// The definition, pixel by pixel.
    fn reference<S: Sample>(
        image: &Samples<'_, S>,
        mask: Option<&GrayImage>,
        threshold: S,
    ) -> CoverageReport {
        let (full, limit): (u32, u32) = (S::FULL.into(), threshold.into());
        let mut tally = Tally::default();
        let channels = usize::from(image.channels);
        for (i, pixel) in image.data.chunks(channels).enumerate() {
            if mask.is_some_and(|mask| mask.as_raw()[i] == 0) {
                continue;
            }
            tally.pixels += 1;
            for (channel, value) in pixel.iter().enumerate() {
                let value: u32 = (*value).into();
                let weighted = image.alpha && channel + 1 < channels;
                let weight = if weighted {
                    pixel[channels - 1].into()
                } else {
                    full
                };
                let product = u64::from(value) * u64::from(weight);
                tally.sums[channel] += u128::from(product);
                let limit = u64::from(limit) * u64::from(full);
                tally.above[channel] += u64::from(product > limit);
            }
        }
        tally.report(channels, image.alpha, full)
    }

    /// One thread and many bands, with and without mask and alpha, give what the definition gives.
    fn check<S: Sample + std::fmt::Debug>(image: Samples<'_, S>, mask: &GrayImage, threshold: S) {
        for mask in [None, Some(mask)] {
            let expected = reference(&image, mask, threshold);
            for min_elements in [0, usize::MAX] {
                let found =
                    with_min_elements(min_elements, || coverage_samples(image, mask, threshold));
                assert_eq!(found.as_ref(), Ok(&expected), "{min_elements}");
            }
        }
    }

    #[rstest]
    fn every_layout_gives_what_the_definition_gives(
        #[values(1, 2, 3, 4)] channels: u8,
        #[values(false, true)] alpha: bool,
        #[values(0, 63, 255)] threshold: u8,
    ) {
        if alpha && channels == 1 {
            return;
        }
        let (bytes, mask) = fixture(channels);
        let samples = Samples::new(&bytes, (1031, 7), channels);
        let samples = if alpha { samples.with_alpha() } else { samples };
        check(samples, &mask, threshold);

        // 16-bit values that are no multiple of 257.
        let wide: Vec<u16> = (bytes.iter().zip(bytes.iter().rev()))
            .map(|(high, low)| u16::from_be_bytes([*high, *low]))
            .collect();
        let samples = Samples {
            data: &wide,
            size: samples.size,
            channels,
            alpha,
        };
        check(samples, &mask, u16::from(threshold) * 257);
    }

    /// The most a block can add up to does not wrap, and neither does a report of more pixels than memory can hold.
    #[test]
    fn the_largest_values_do_not_overflow() {
        let block = [[u16::MAX]; BLOCK];
        let full = u64::from(u16::MAX);
        let (sum, above) = tally_channel(&block, 0, &[u16::MAX; BLOCK], 0);
        assert_eq!((sum, above), (BLOCK as u64 * full * full, BLOCK as u32));

        let half = Tally {
            pixels: u64::MAX / 2,
            sums: [u128::from(u64::MAX / 2) * u128::from(full * full); 4],
            above: [u64::MAX / 2; 4],
        };
        let report = half.join(&half).report(4, true, u32::from(u16::MAX));
        assert_eq!(report.pixels, u64::MAX - 1);
        let alpha = report.alpha.expect("the picture has alpha");
        for channel in report.channels.iter().chain([&alpha]) {
            assert_eq!((channel.sum, channel.mean_ppm()), (channel.full, 1_000_000));
            assert_eq!(channel.above, u64::MAX - 1);
        }
    }

    #[rstest]
    #[case::nothing_measured(0, 0, 0)]
    #[case::below_a_half(1, 2_000_001, 0)]
    #[case::a_half_goes_up(1, 2_000_000, 1)]
    #[case::one_and_a_half(3, 2_000_000, 2)]
    #[case::full(7, 7, 1_000_000)]
    fn parts_per_million_round_half_up(#[case] sum: u128, #[case] full: u128, #[case] ppm: u32) {
        let above = 0;
        assert_eq!(ChannelCoverage { sum, full, above }.mean_ppm(), ppm);
    }

    /// These fractions are exact in binary, so the comparison is exact too.
    #[rstest]
    #[case::nothing_measured(0, 0, 0.0)]
    #[case::nothing_used(0, 8, 0.0)]
    #[case::three_quarters(6, 8, 0.75)]
    #[case::full(8, 8, 1.0)]
    fn the_mean_is_a_fraction_of_full(#[case] sum: u128, #[case] full: u128, #[case] mean: f64) {
        let above = 0;
        assert_eq!(ChannelCoverage { sum, full, above }.mean(), mean);
    }
}
