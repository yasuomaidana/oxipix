//! Bilateral filter with precomputed weights, as in OpenCV.
//!
//! Each output pixel is the average of the neighbours inside a disc, weighted by the distance in the picture
//! and by how different the neighbour looks: the sum of absolute channel differences indexes a table built
//! once from `sigma_color`, so a tap costs a table read and a few multiply-adds instead of an `exp`. Pixels
//! outside the picture repeat the nearest edge pixel.

use crate::rows::for_each_band;
use image::{ImageBuffer, Pixel};

mod rows;

/// [`rows::filter_band`] for one number of channels.
type BandKernel = fn(&[u8], usize, &Plan, usize, &mut [u8]);

/// The kernel for each number of channels, from one to four.
const BY_CHANNELS: [BandKernel; 4] = [
    rows::filter_band::<1>,
    rows::filter_band::<2>,
    rows::filter_band::<3>,
    rows::filter_band::<4>,
];

/// Entries of the colour table: enough for the largest sum of differences of four channels.
const TABLE: usize = 1024;

/// A neighbour inside the disc, as an offset from the centre, and `exp(-d^2 / (2 sigma_space^2))` of its
/// distance `d`.
struct Tap {
    dx: isize,
    dy: isize,
    weight: f32,
}

/// The taps of the disc, row by row, and `colour[a] = exp(-a^2 / (2 sigma_color^2))`.
struct Plan {
    radius: usize,
    taps: Vec<Tap>,
    colour: [f32; TABLE],
}

impl Plan {
    fn new(radius: usize, sigma_color: f32, sigma_space: f32) -> Self {
        let space = -0.5 / (sigma_space * sigma_space);
        let coefficient = -0.5 / (sigma_color * sigma_color);
        let reach = radius as isize;
        let taps = (-reach..=reach)
            .flat_map(|dy| (-reach..=reach).map(move |dx| (dx, dy)))
            .filter(|(dx, dy)| dx * dx + dy * dy <= reach * reach)
            .map(|(dx, dy)| Tap {
                dx,
                dy,
                weight: ((dx * dx + dy * dy) as f32 * space).exp(),
            })
            .collect();
        Self {
            radius,
            taps,
            colour: std::array::from_fn(|a| ((a * a) as f32 * coefficient).exp()),
        }
    }
}

/// The plan of [`bilateral_filter`] as flat buffers, for the GPU twin: `[dx, dy, weight]` for each tap (the
/// offsets as two's complement, the spatial weight as its bits), and the colour table of `255 * channels + 1`
/// weights.
#[doc(hidden)]
#[must_use]
pub fn plan_buffers(
    radius: u32,
    channels: u8,
    sigma_color: f32,
    sigma_space: f32,
) -> (Vec<u32>, Vec<f32>) {
    let plan = Plan::new(radius as usize, sigma_color, sigma_space);
    let taps = plan
        .taps
        .iter()
        .flat_map(|tap| [tap.dx as u32, tap.dy as u32, tap.weight.to_bits()])
        .collect();
    let colour = plan.colour[..=255 * usize::from(channels)].to_vec();
    (taps, colour)
}

/// Edge-preserving smoothing: `radius` is the window half-size, `sigma_color` says how different two pixels
/// may be and still mix, `sigma_space` how far apart.
///
/// # Panics
///
/// Panics when a sigma is not positive.
#[must_use]
pub fn bilateral_filter<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    radius: u32,
    sigma_color: f32,
    sigma_space: f32,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    assert!(
        sigma_color > 0.0 && sigma_space > 0.0,
        "the sigmas must be positive"
    );
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 || radius == 0 {
        return image.clone();
    }
    let width = w as usize;
    let plan = Plan::new(radius as usize, sigma_color, sigma_space);
    let row_len = width * usize::from(P::CHANNEL_COUNT);
    let mut out = vec![0u8; row_len * h as usize];
    let source = image.as_raw().as_slice();
    for_each_band(&mut out, row_len, |first, band| {
        let kernel = BY_CHANNELS[usize::from(P::CHANNEL_COUNT) - 1];
        kernel(source, width, &plan, first, band);
    });
    ImageBuffer::from_raw(w, h, out).expect("same length as the input buffer")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use rstest::rstest;

    /// The definition, pixel by pixel: the taps in row order, coordinates clamped to the picture.
    fn by_definition<P: Pixel<Subpixel = u8>>(
        image: &ImageBuffer<P, Vec<u8>>,
        radius: i64,
        sigma_color: f32,
        sigma_space: f32,
    ) -> Vec<u8> {
        let (w, h) = (i64::from(image.width()), i64::from(image.height()));
        let at =
            |x: i64, y: i64| image.get_pixel(x.clamp(0, w - 1) as u32, y.clamp(0, h - 1) as u32);
        let space = -0.5 / (sigma_space * sigma_space);
        let colour = -0.5 / (sigma_color * sigma_color);
        let mut out = Vec::new();
        for (x, y) in (0..h).flat_map(|y| (0..w).map(move |x| (x, y))) {
            let (mut sum, mut total) = ([0.0f32; 4], 0.0f32);
            for (dx, dy) in (-radius..=radius)
                .flat_map(|dy| (-radius..=radius).map(move |dx| (dx, dy)))
                .filter(|(dx, dy)| dx * dx + dy * dy <= radius * radius)
            {
                let near = at(x + dx, y + dy).channels();
                let a: u32 = near
                    .iter()
                    .zip(at(x, y).channels())
                    .map(|(a, b)| u32::from(a.abs_diff(*b)))
                    .sum();
                let weight =
                    ((dx * dx + dy * dy) as f32 * space).exp() * ((a * a) as f32 * colour).exp();
                total += weight;
                near.iter()
                    .zip(&mut sum)
                    .for_each(|(v, s)| *s += weight * f32::from(*v));
            }
            let c = usize::from(P::CHANNEL_COUNT);
            out.extend(sum[..c].iter().map(|s| (s / total + 0.5) as u8));
        }
        out
    }

    fn assert_as_defined<P: Pixel<Subpixel = u8>>(width: u32, height: u32, radius: u32) {
        let c = u32::from(P::CHANNEL_COUNT);
        let bytes = noise(width * c, height, radius + 3).into_raw();
        let image = ImageBuffer::<P, _>::from_raw(width, height, bytes).expect("sized to fit");
        // Narrow and wide colour kernels, on one band and on many.
        for sigma_color in [12.0, 90.0] {
            let expected = by_definition(&image, i64::from(radius), sigma_color, 2.0);
            let filtered = bilateral_filter(&image, radius, sigma_color, 2.0);
            assert_eq!(filtered.into_raw(), expected, "{width}x{height} r{radius}");
            let banded = crate::rows::with_min_elements(1, || {
                bilateral_filter(&image, radius, sigma_color, 2.0)
            });
            assert_eq!(
                banded.into_raw(),
                expected,
                "banded {width}x{height} r{radius}"
            );
        }
    }

    #[rstest]
    fn every_size_radius_and_layout_matches_the_definition(
        #[values((1, 1), (2, 9), (15, 4), (16, 16), (17, 3), (33, 40), (47, 1))] size: (u32, u32),
        #[values(1, 2, 3, 4, 5, 6)] radius: u32,
    ) {
        let (w, h) = size;
        assert_as_defined::<Luma<u8>>(w, h, radius);
        assert_as_defined::<image::LumaA<u8>>(w, h, radius);
        assert_as_defined::<Rgb<u8>>(w, h, radius);
        assert_as_defined::<image::Rgba<u8>>(w, h, radius);
    }

    #[test]
    fn the_flat_plan_lists_the_disc_and_the_colour_weights() {
        let (taps, colour) = plan_buffers(1, 2, 30.0, 2.0);
        let near = (-0.125f32).exp().to_bits();
        let back = u32::MAX;
        assert_eq!(
            taps,
            [
                [0, back, near],
                [back, 0, near],
                [0, 0, 1.0f32.to_bits()],
                [1, 0, near],
                [0, 1, near],
            ]
            .concat()
        );
        assert_eq!(colour.len(), 511);
        assert_eq!(colour[30], (-0.5f32).exp());
    }

    #[test]
    fn flat_regions_stay_flat_and_steps_stay_sharp() {
        let step = GrayImage::from_fn(30, 12, |x, _| Luma([if x < 15 { 40 } else { 220 }]));
        let filtered = bilateral_filter(&step, 3, 20.0, 3.0);
        assert_eq!(filtered, step);
    }

    #[test]
    fn noise_is_smoothed_inside_a_region() {
        let noisy = GrayImage::from_fn(40, 40, |x, y| {
            Luma([(120 + noise(40, 40, 6).get_pixel(x, y).0[0] / 16) as u8])
        });
        let filtered = bilateral_filter(&noisy, 2, 30.0, 2.0);
        let spread = |image: &GrayImage| {
            let (lo, hi) = image
                .iter()
                .fold((255u8, 0u8), |(l, h), v| (l.min(*v), h.max(*v)));
            hi - lo
        };
        assert!(spread(&filtered) < spread(&noisy));
    }

    #[test]
    fn colour_pictures_mix_only_similar_pixels() {
        let image = RgbImage::from_fn(24, 10, |x, _| {
            if x < 12 {
                Rgb([200, 10, 10])
            } else {
                Rgb([10, 10, 200])
            }
        });
        assert_eq!(bilateral_filter(&image, 2, 15.0, 2.0), image);
    }

    #[test]
    fn matches_the_definition_for_one_pixel() {
        let image = noise(9, 9, 12);
        let (radius, sc, ss) = (2usize, 25.0f32, 1.5f32);
        let filtered = bilateral_filter(&image, radius as u32, sc, ss);
        let (cx, cy) = (4i64, 4i64);
        let centre = f32::from(image.get_pixel(4, 4).0[0]);
        let (mut num, mut den) = (0.0f32, 0.0f32);
        for dy in -(radius as i64)..=radius as i64 {
            for dx in -(radius as i64)..=radius as i64 {
                let d2 = (dx * dx + dy * dy) as f32;
                if d2 > (radius * radius) as f32 {
                    continue;
                }
                let v = f32::from(image.get_pixel((cx + dx) as u32, (cy + dy) as u32).0[0]);
                let weight =
                    (-0.5 * d2 / (ss * ss)).exp() * (-0.5 * (v - centre).powi(2) / (sc * sc)).exp();
                num += weight * v;
                den += weight;
            }
        }
        assert_eq!(filtered.get_pixel(4, 4).0[0], (num / den + 0.5) as u8);
    }

    #[rstest]
    #[case(0, 10.0, 1.0)]
    fn a_zero_radius_or_empty_picture_is_returned_as_it_is(
        #[case] radius: u32,
        #[case] sc: f32,
        #[case] ss: f32,
    ) {
        let image = noise(5, 5, 1);
        assert_eq!(bilateral_filter(&image, radius, sc, ss), image);
        let empty = GrayImage::new(0, 4);
        assert_eq!(bilateral_filter(&empty, 2, sc, ss), empty);
    }

    #[rstest]
    #[case(0.0, 1.0)]
    #[case(1.0, 0.0)]
    #[should_panic(expected = "positive")]
    fn non_positive_sigmas_panic(#[case] sc: f32, #[case] ss: f32) {
        let _ = bilateral_filter(&noise(4, 4, 1), 1, sc, ss);
    }
}
