//! Histograms, Otsu's level, binary and adaptive thresholds and a fused HSV range test.

mod adaptive;
mod simd;

pub use adaptive::adaptive_threshold;

use super::hsv::{BLOCK, mask_block};
use crate::bands::{filled, for_each_band};
use image::{GrayImage, RgbImage};

/// Counters between two sub-histograms of [`histogram`]: 256 grey levels and padding.
const STRIDE: usize = 272;

/// Count of every grey level.
///
/// Sixteen pixels are read as one `u128` and counted into sixteen interleaved sub-histograms, so neither the
/// loads of the pixels nor a run of equal grey levels (which would chain increments of one counter through the
/// store buffer) limit the loop. The sub-histograms are 272 counters apart, not 256, so that equal grey
/// levels of neighbouring pixels do not land on addresses a power of two apart (which the load unit can mistake
/// for the same address).
#[must_use]
pub fn histogram(data: &[u8]) -> [u32; 256] {
    let mut parts = [[0u32; STRIDE]; 16];
    let (chunks, rest) = data.as_chunks::<16>();
    for chunk in chunks {
        let word = u128::from_le_bytes(*chunk);
        for (lane, part) in parts.iter_mut().enumerate() {
            part[usize::from((word >> (8 * lane)) as u8)] += 1;
        }
    }
    for value in rest {
        parts[0][usize::from(*value)] += 1;
    }
    let mut counts = [0u32; 256];
    for part in &parts {
        for (total, count) in counts.iter_mut().zip(&part[..256]) {
            *total += count;
        }
    }
    counts
}

/// Otsu's level: the one that maximises the between-class variance of the grey levels.
#[must_use]
pub fn otsu_level(image: &GrayImage) -> u8 {
    let counts = histogram(image.as_raw());
    let total = image.as_raw().len() as f64;
    let sum_all: f64 = counts
        .iter()
        .enumerate()
        .map(|(i, c)| i as f64 * f64::from(*c))
        .sum();
    let (mut below, mut sum_below, mut best, mut level) = (0.0f64, 0.0f64, -1.0f64, 0u8);
    for (i, count) in counts.iter().enumerate() {
        below += f64::from(*count);
        sum_below += i as f64 * f64::from(*count);
        let above = total - below;
        if below == 0.0 || above == 0.0 {
            continue;
        }
        let (m_below, m_above) = (sum_below / below, (sum_all - sum_below) / above);
        let variance = below * above * (m_below - m_above).powi(2);
        if variance > best {
            (best, level) = (variance, i as u8);
        }
    }
    level
}

/// 255 where the pixel is above `level`, 0 elsewhere.
#[must_use]
pub fn threshold_binary(image: &GrayImage, level: u8) -> GrayImage {
    let data = image
        .as_raw()
        .iter()
        .map(|p| if *p > level { 255 } else { 0 })
        .collect();
    GrayImage::from_raw(image.width(), image.height(), data)
        .expect("same length as the input buffer")
}

/// A range in HSV space with OpenCV's 8-bit full-range hue (0 to 255 around the circle).
///
/// A range with `hue_low > hue_high` wraps through 0, as red does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HsvRange {
    /// First hue of the range.
    pub hue_low: u8,
    /// Last hue of the range.
    pub hue_high: u8,
    /// Smallest saturation.
    pub saturation: u8,
    /// Smallest value.
    pub value: u8,
}

/// Hue (0..=255 around the circle), saturation and value of an RGB pixel, in integers.
#[must_use]
pub fn rgb_to_hsv_full(r: u8, g: u8, b: u8) -> (u8, u8, u8) {
    let (r, g, b) = (i32::from(r), i32::from(g), i32::from(b));
    let (high, low) = (r.max(g).max(b), r.min(g).min(b));
    let spread = high - low;
    if spread == 0 {
        return (0, 0, high as u8);
    }
    let sector = if high == r {
        (g - b) * 256 / (6 * spread)
    } else if high == g {
        (b - r) * 256 / (6 * spread) + 256 / 3
    } else {
        (r - g) * 256 / (6 * spread) + 512 / 3
    };
    (
        sector.rem_euclid(256) as u8,
        (spread * 255 / high) as u8,
        high as u8,
    )
}

/// Mask bytes from which the rows are split across threads (with `parallel`).
const PARALLEL_FROM: usize = 1 << 16;

/// 255 where the pixel's HSV colour is inside any of `ranges` (hue within the range, at least the saturation
/// and value), computed in one pass without an intermediate HSV image (`cvtColor` + `inRange` + `bitwise_or`).
#[must_use]
pub fn in_range_hsv(image: &RgbImage, ranges: &[HsvRange]) -> GrayImage {
    let (width, height) = image.dimensions();
    let row_len = width as usize;
    let len = row_len * height as usize;
    let rgb = &image.as_raw()[..len * 3];
    let data = filled(len, |out| {
        for_each_band(PARALLEL_FROM, out, row_len.max(1), |first, band| {
            let source = &rgb[first * row_len * 3..][..band.len() * 3];
            band.write_rows(BLOCK, |k, chunk| {
                let n = chunk.len();
                let mask = mask_block(&source[k * BLOCK * 3..][..n * 3], ranges);
                chunk.zip_from(&mask[..n], &mask[..n], |byte, _| byte)
            })
        })
    });
    GrayImage::from_raw(width, height, data).expect("one byte per pixel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgb};
    use rstest::rstest;

    #[rstest]
    #[case(0)]
    #[case(1)]
    #[case(3)]
    #[case(1000)]
    fn the_histogram_counts_every_value(#[case] len: usize) {
        let data: Vec<u8> = (0..len).map(|i| (i * 7 % 13) as u8).collect();
        let counts = histogram(&data);
        assert_eq!(counts.iter().sum::<u32>() as usize, len);
        for v in 0..13u8 {
            assert_eq!(
                counts[usize::from(v)] as usize,
                data.iter().filter(|d| **d == v).count()
            );
        }
    }

    #[rstest]
    #[case(15)]
    #[case(16)]
    #[case(17)]
    #[case(4099)]
    fn the_histogram_matches_a_plain_count_over_every_grey_level(#[case] len: usize) {
        let data: Vec<u8> = (0..len).map(|i| (i * 131 + i / 7) as u8).collect();
        let mut want = [0u32; 256];
        for value in &data {
            want[usize::from(*value)] += 1;
        }
        assert_eq!(histogram(&data), want);
        let flat = vec![200u8; len];
        assert_eq!(histogram(&flat)[200] as usize, len);
    }

    #[test]
    fn otsu_splits_two_populations_between_them() {
        let image = GrayImage::from_fn(40, 10, |x, _| Luma([if x < 20 { 30 } else { 200 }]));
        let level = otsu_level(&image);
        assert!((30..200).contains(&level), "{level}");
        let mask = threshold_binary(&image, level);
        assert_eq!(
            (mask.get_pixel(0, 0).0[0], mask.get_pixel(39, 0).0[0]),
            (0, 255)
        );
        assert_eq!(otsu_level(&GrayImage::from_pixel(4, 4, Luma([9]))), 0);
    }

    #[rstest]
    #[case([255, 0, 0], (0, 255, 255))]
    #[case([0, 255, 0], (85, 255, 255))]
    #[case([0, 0, 255], (170, 255, 255))]
    #[case([128, 128, 128], (0, 0, 128))]
    #[case([0, 0, 0], (0, 0, 0))]
    fn hsv_matches_the_primary_colours(#[case] rgb: [u8; 3], #[case] want: (u8, u8, u8)) {
        assert_eq!(rgb_to_hsv_full(rgb[0], rgb[1], rgb[2]), want);
    }

    /// The definition of the mask, one pixel at a time.
    fn pixel_by_pixel(image: &RgbImage, ranges: &[HsvRange]) -> Vec<u8> {
        image
            .pixels()
            .map(|p| {
                let (h, s, v) = rgb_to_hsv_full(p.0[0], p.0[1], p.0[2]);
                let inside = ranges.iter().any(|r| {
                    let in_hue = if r.hue_low <= r.hue_high {
                        (r.hue_low..=r.hue_high).contains(&h)
                    } else {
                        h >= r.hue_low || h <= r.hue_high
                    };
                    in_hue && s >= r.saturation && v >= r.value
                });
                if inside { 255 } else { 0 }
            })
            .collect()
    }

    fn range(hue_low: u8, hue_high: u8, saturation: u8, value: u8) -> HsvRange {
        HsvRange {
            hue_low,
            hue_high,
            saturation,
            value,
        }
    }

    /// Colours spread over the whole cube, black, white and greys included.
    fn colours(width: u32, height: u32) -> RgbImage {
        RgbImage::from_fn(width, height, |x, y| {
            let i = y * width + x;
            let level = |n: u32| ((i / n % 18) * 15) as u8;
            Rgb([level(1), level(18), level(324)])
        })
    }

    #[rstest]
    #[case::red(vec![range(244, 255, 128, 102), range(0, 11, 128, 102)])]
    #[case::wrapping(vec![range(200, 90, 1, 0)])]
    #[case::everything(vec![range(0, 255, 0, 0)])]
    #[case::wrapping_everything(vec![range(31, 30, 0, 0)])]
    #[case::one_hue(vec![range(85, 85, 255, 255)])]
    #[case::any_saturation_of_dark(vec![range(0, 0, 0, 0)])]
    #[case::saturated_black_is_nothing(vec![range(0, 255, 1, 0)])]
    #[case::no_range(Vec::new())]
    fn the_mask_equals_the_per_pixel_definition(
        #[case] ranges: Vec<HsvRange>,
        #[values((1, 1), (31, 3), (32, 2), (33, 5), (97, 61), (641, 420), (0, 4), (4, 0))] size: (
            u32,
            u32,
        ),
    ) {
        let image = colours(size.0, size.1);
        let mask = in_range_hsv(&image, &ranges);
        assert_eq!(mask.dimensions(), size);
        assert_eq!(mask.into_raw(), pixel_by_pixel(&image, &ranges));
    }

    #[test]
    fn red_wraps_through_zero_and_other_hues_are_excluded() {
        let image = RgbImage::from_fn(3, 1, |x, _| match x {
            0 => Rgb([250, 5, 5]),
            1 => Rgb([250, 5, 40]),
            _ => Rgb([5, 5, 250]),
        });
        let red = [
            HsvRange {
                hue_low: 244,
                hue_high: 255,
                saturation: 128,
                value: 102,
            },
            HsvRange {
                hue_low: 0,
                hue_high: 11,
                saturation: 128,
                value: 102,
            },
        ];
        let mask = in_range_hsv(&image, &red);
        assert_eq!(mask.as_raw(), &[255, 255, 0]);
        let wrapping = HsvRange {
            hue_low: 244,
            hue_high: 11,
            saturation: 128,
            value: 102,
        };
        assert_eq!(in_range_hsv(&image, &[wrapping]).as_raw(), &[255, 255, 0]);
        let dark = HsvRange {
            hue_low: 0,
            hue_high: 11,
            saturation: 0,
            value: 255,
        };
        assert!(in_range_hsv(&image, &[dark]).iter().all(|v| *v == 0));
    }
}
