//! Known answers for the coverage of each channel, over a whole picture and over a mask, compared as exact integers.

use crate::draw::rectangles;
use image::{GrayImage, ImageBuffer, Luma, LumaA, Rgb, RgbImage, Rgba, RgbaImage};
use oxipix_imgproc::coverage::{
    ChannelCoverage, CoverageError, CoverageReport, Samples, coverage, coverage_samples,
};
use rstest::rstest;

/// Sum, count above the threshold and mean in parts per million of every channel, alpha last.
fn numbers(report: &CoverageReport) -> Vec<(u128, u64, u32)> {
    let one = |channel: &ChannelCoverage| (channel.sum, channel.above, channel.mean_ppm());
    report
        .channels
        .iter()
        .chain(&report.alpha)
        .map(one)
        .collect()
}

#[test]
fn one_value_in_one_channel() {
    let image = RgbImage::from_pixel(10, 10, Rgb([128, 0, 0]));
    let report = coverage(&image, None, 0).unwrap();
    assert_eq!(report.pixels, 100);
    assert_eq!(report.alpha, None);
    let first = (100 * 128 * 255, 100, 501_961);
    assert_eq!(numbers(&report), [first, (0, 0, 0), (0, 0, 0)]);
    assert_eq!(report.channels[0].mean(), 128.0 / 255.0);
}

#[test]
fn alpha_weights_the_colours_and_is_measured_itself() {
    let image = RgbaImage::from_pixel(10, 10, Rgba([128, 0, 0, 128]));
    let report = coverage(&image, None, 0).unwrap();
    // 128 * 128 / 255^2 is 0.2519646.
    let first = (100 * 128 * 128, 100, 251_965);
    let alpha = (100 * 128, 100, 501_961);
    assert_eq!(numbers(&report), [first, (0, 0, 0), (0, 0, 0), alpha]);
}

#[rstest]
#[case::opaque(255, 1_000_000)]
#[case::half_transparent(128, 501_961)]
#[case::transparent(0, 0)]
fn full_value_has_the_mean_of_its_alpha(#[case] alpha: u8, #[case] ppm: u32) {
    let image = ImageBuffer::from_pixel(9, 4, LumaA([255u8, alpha]));
    let report = coverage(&image, None, 0).unwrap();
    assert_eq!(report.channels[0].mean_ppm(), ppm);
    assert_eq!(report.channels[0].mean(), f64::from(alpha) / 255.0);
}

/// Only values above the threshold count, after the weighting: 200 at an alpha of 128 is 100.4.
#[rstest]
#[case(100, 6, 6)]
#[case(101, 0, 6)]
#[case(127, 0, 6)]
#[case(128, 0, 0)]
fn the_threshold_is_for_the_weighted_value(
    #[case] threshold: u8,
    #[case] value: u64,
    #[case] alpha: u64,
) {
    let image = ImageBuffer::from_pixel(3, 2, LumaA([200u8, 128]));
    let report = coverage(&image, None, threshold).unwrap();
    let above: Vec<u64> = numbers(&report).iter().map(|channel| channel.1).collect();
    assert_eq!(above, [value, alpha]);
}

#[test]
fn only_the_pixels_of_the_mask_are_measured() {
    // 37 pixels: 5 x 7 and 2 x 1. The picture is 200 inside them and 255 outside.
    let mask = rectangles((10, 10), &[(1, 1, 5, 7), (8, 9, 2, 1)]);
    let image = GrayImage::from_fn(10, 10, |x, y| {
        Luma([if mask.get_pixel(x, y).0[0] == 0 {
            255
        } else {
            200
        }])
    });
    let report = coverage(&image, Some(&mask), 200).unwrap();
    assert_eq!(report.pixels, 37);
    assert_eq!(numbers(&report), [(37 * 200 * 255, 0, 784_314)]);
}

#[test]
fn sixteen_bits_agree_with_eight() {
    let value = |x: u32, y: u32, c: u32| ((x * 31 + y * 17 + c * 71) % 256) as u8;
    let pixel = |x, y| [0, 1, 2, 3].map(|c| value(x, y, c));
    let narrow = RgbaImage::from_fn(40, 30, |x, y| Rgba(pixel(x, y)));
    let wide = ImageBuffer::from_fn(40, 30, |x, y| Rgba(pixel(x, y).map(|v| u16::from(v) * 257)));
    let narrow = coverage(&narrow, None, 90).unwrap();
    let wide = coverage(&wide, None, 90 * 257).unwrap();
    for (narrow, wide) in numbers(&narrow).iter().zip(numbers(&wide)) {
        assert_eq!((narrow.1, narrow.2), (wide.1, wide.2));
        assert!(narrow.0 > 0);
    }
}

/// Four channels without alpha: the last one is measured like the others and weights nothing.
#[test]
fn four_channels_without_alpha() {
    let samples = [255u8, 51, 0, 102].repeat(6);
    let samples = Samples::new(&samples, (3, 2), 4);
    let report = coverage_samples(samples, None, 51).unwrap();
    let means: Vec<_> = numbers(&report).iter().map(|c| (c.1, c.2)).collect();
    assert_eq!(means, [(6, 1_000_000), (0, 200_000), (0, 0), (6, 400_000)]);
    assert_eq!(report.alpha, None);
    let weighted = coverage_samples(samples.with_alpha(), None, 51).unwrap();
    assert_eq!(weighted.channels[0].mean_ppm(), 400_000);
}

#[rstest]
#[case::no_width((0, 5), None)]
#[case::no_height((5, 0), None)]
#[case::empty_mask((5, 5), Some(GrayImage::new(5, 5)))]
fn nothing_to_measure_is_a_report_of_zeros(
    #[case] (width, height): (u32, u32),
    #[case] mask: Option<GrayImage>,
) {
    let image = RgbaImage::from_pixel(width, height, Rgba([255; 4]));
    let report = coverage(&image, mask.as_ref(), 0).unwrap();
    assert_eq!(report.pixels, 0);
    assert_eq!(numbers(&report), [(0, 0, 0); 4]);
    assert_eq!(report.channels[0].mean(), 0.0);
}

/// `ImageBuffer` accepts a buffer that is longer than the picture; the rest is not part of it.
#[test]
fn samples_behind_the_picture_are_left_out() {
    let image = GrayImage::from_raw(2, 2, vec![255; 9]).unwrap();
    let mask = GrayImage::from_raw(2, 2, vec![1; 7]).unwrap();
    let report = coverage(&image, Some(&mask), 0).unwrap();
    assert_eq!((report.pixels, report.channels[0].sum), (4, 4 * 255 * 255));
}

#[test]
fn a_mask_of_another_size_is_refused() {
    let narrow = GrayImage::new(4, 3);
    let wide = ImageBuffer::<Luma<u16>, _>::new(4, 3);
    let mask = GrayImage::new(3, 4);
    let error = coverage(&narrow, Some(&mask), 0).unwrap_err();
    assert_eq!(coverage(&wide, Some(&mask), 0), Err(error));
    let (image, mask) = ((4, 3), (3, 4));
    assert_eq!(error, CoverageError::MaskSize { image, mask });
    assert_eq!(error.to_string(), "the mask is 3x4, the picture 4x3");
}

#[rstest]
#[case::no_channel(0, false, 0, "0 channels, but 1 to 4 can be measured")]
#[case::five_channels(5, false, 30, "5 channels, but 1 to 4 can be measured")]
#[case::only_alpha(1, true, 6, "1 channels, but 2 to 4 can be measured")]
#[case::too_short(3, false, 17, "the picture needs 18 samples, not 17")]
#[case::too_long(3, true, 19, "the picture needs 18 samples, not 19")]
fn samples_that_are_no_picture_are_refused(
    #[case] channels: u8,
    #[case] alpha: bool,
    #[case] len: usize,
    #[case] message: &str,
) {
    let data = vec![0u16; len];
    let samples = Samples::new(&data, (3, 2), channels);
    let samples = if alpha { samples.with_alpha() } else { samples };
    let error = coverage_samples(samples, None, 0).unwrap_err();
    assert_eq!(error.to_string(), message);
}
