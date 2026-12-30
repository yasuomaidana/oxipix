//! Box and Gaussian blur on 8-bit images with integer weights.
//!
//! Both are separable. Box windows add up the halves of the window along a row and keep running sums down the columns
//! (see `boxed`). Gaussian windows of up to 33 taps sum all taps in one pass over a ring of rows (see `fixed`, and
//! `wide` from 11 taps); the others sum `weight * pixel` over shifted copies of a row into 16-bit lanes (the weights add
//! up to at most 257, so a sum of 8-bit values cannot overflow) and divide once at the end. All ways give the same bytes.
//! Pixels outside the picture repeat the nearest edge pixel. Results differ from an exact floating-point
//! blur by at most 1 level, because the intermediate image is rounded to 8 bits as well.

mod boxed;
mod fixed;
mod simd;
mod wide;

pub(super) use fixed::Window;
pub(super) use wide::Wide;

use crate::rows::{accumulate, clamp_row, for_each_band, pad_row};
use fixed::Threads;
use image::{ImageBuffer, Pixel};

/// Largest radius whose weights still fit a 16-bit sum of 8-bit values.
const MAX_RADIUS: u32 = 128;

/// Integer Gaussian weights for `2 * radius + 1` taps that add up to exactly 256. Public so that the GPU twin
/// uses the same ones.
#[doc(hidden)]
#[must_use]
pub fn gaussian_weights(sigma: f32, radius: u32) -> Vec<u16> {
    let raw: Vec<f32> = (0..=2 * radius)
        .map(|i| {
            let d = i as f32 - radius as f32;
            (-d * d / (2.0 * sigma * sigma)).exp()
        })
        .collect();
    let total: f32 = raw.iter().sum();
    let mut weights: Vec<u16> = raw
        .iter()
        .map(|w| (w / total * 256.0).round() as u16)
        .collect();
    let drift = 256 - weights.iter().map(|w| i32::from(*w)).sum::<i32>();
    let middle = weights.len() / 2;
    weights[middle] = (i32::from(weights[middle]) + drift) as u16;
    weights
}

/// Weighted sum of shifted row slices into `acc`, then `out = round(acc / total)`.
fn finish(acc: &[u16], inverse: f32, out: &mut [u8]) {
    out.iter_mut()
        .zip(acc)
        .for_each(|(o, a)| *o = (f32::from(*a) * inverse + 0.5) as u8);
}

/// Runs the horizontal then the vertical pass with the same integer `weights`.
fn separable<P>(image: &ImageBuffer<P, Vec<u8>>, weights: &[u16]) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return image.clone();
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let row_len = w as usize * channels;
    let raw = &image.as_raw()[..row_len * h as usize];
    let out = separable_bytes(raw, (row_len, channels), weights);
    ImageBuffer::from_raw(w, h, out).expect("same length as the input buffer")
}

/// [`separable`] on the bytes of a picture that has rows and columns.
fn separable_bytes(raw: &[u8], (row_len, channels): (usize, usize), weights: &[u16]) -> Vec<u8> {
    let (height, radius) = (raw.len() / row_len, weights.len() / 2);
    let inverse = 1.0 / weights.iter().map(|w| f32::from(*w)).sum::<f32>();
    let mut across = vec![0u8; row_len * height];
    for_each_band(&mut across, row_len, |first, band| {
        let (mut padded, mut acc) = (Vec::new(), vec![0u16; row_len]);
        for (k, dst) in band.chunks_exact_mut(row_len).enumerate() {
            pad_row(
                &raw[(first + k) * row_len..][..row_len],
                channels,
                radius,
                &mut padded,
            );
            acc.fill(0);
            for (t, weight) in weights.iter().enumerate() {
                accumulate(&mut acc, &padded[t * channels..], *weight);
            }
            finish(&acc, inverse, dst);
        }
    });
    let mut out = vec![0u8; row_len * height];
    for_each_band(&mut out, row_len, |first, band| {
        let mut acc = vec![0u16; row_len];
        for (k, dst) in band.chunks_exact_mut(row_len).enumerate() {
            acc.fill(0);
            for (t, weight) in weights.iter().enumerate() {
                let row = clamp_row(first + k, t as isize - radius as isize, height);
                accumulate(&mut acc, &across[row * row_len..][..row_len], *weight);
            }
            finish(&acc, inverse, dst);
        }
    });
    out
}

/// Mean over the `(2 * radius + 1)` square window (`cv::blur`), applied to every channel.
///
/// # Panics
///
/// Panics when `radius` is larger than 128.
#[must_use]
pub fn box_blur<P>(image: &ImageBuffer<P, Vec<u8>>, radius: u32) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    assert!(
        radius <= MAX_RADIUS,
        "the radius must be at most {MAX_RADIUS}"
    );
    boxed::blur(image, radius as usize)
}

/// Gaussian blur with spread `sigma` and `radius` taps on each side.
///
/// # Panics
///
/// Panics when `sigma` is not positive or `radius` is larger than 128.
#[must_use]
pub fn gaussian_blur_radius<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    sigma: f32,
    radius: u32,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let weights = checked_weights(sigma, radius);
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return image.clone();
    }
    let channels = usize::from(P::CHANNEL_COUNT);
    let row_len = w as usize * channels;
    let raw = &image.as_raw()[..row_len * h as usize];
    let out = gaussian_bytes(raw, (row_len, channels), &weights);
    ImageBuffer::from_raw(w, h, out).expect("same length as the input buffer")
}

/// The blur of [`gaussian_blur_radius`] on the bytes of a picture, for every pixel type.
///
/// Not generic and never inlined, so that it is compiled once, in this crate: the loops do not depend on what else
/// the calling crate holds, and every caller gets the same code.
#[inline(never)]
fn gaussian_bytes(raw: &[u8], shape: (usize, usize), weights: &[u16]) -> Vec<u8> {
    fixed::blur_bytes(raw, shape, weights, Threads::Shared, &|_, _| {})
        .unwrap_or_else(|| separable_bytes(raw, shape, weights))
}

/// [`gaussian_weights`] for arguments from a caller.
fn checked_weights(sigma: f32, radius: u32) -> Vec<u16> {
    assert!(sigma > 0.0, "sigma must be positive");
    assert!(
        radius <= MAX_RADIUS,
        "the radius must be at most {MAX_RADIUS}"
    );
    gaussian_weights(sigma, radius)
}

/// Taps on each side of [`gaussian_blur`].
fn default_radius(sigma: f32) -> u32 {
    (2.0 * sigma).ceil().max(1.0) as u32
}

/// [`gaussian_blur`], after which `finish` has changed every blurred row: it gets the same row of `image` and the
/// blurred one. Keeps to the threads of the caller's rayon pool.
pub(super) fn gaussian_blur_then<P, F>(
    image: &ImageBuffer<P, Vec<u8>>,
    sigma: f32,
    finish: F,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
    F: Fn(&[u8], &mut [u8]) + Sync,
{
    let weights = checked_weights(sigma, default_radius(sigma));
    fixed::blur(image, &weights, Threads::WithinLimit, &finish).unwrap_or_else(|| {
        let mut out = separable(image, &weights);
        // At least 1: a picture without columns has no rows to finish.
        let row_len = (image.width() as usize * usize::from(P::CHANNEL_COUNT)).max(1);
        let raw = image.as_raw().as_slice();
        for_each_band(&mut out, row_len, |first, band| {
            let sources = raw.chunks_exact(row_len).skip(first);
            for (row, source) in band.chunks_exact_mut(row_len).zip(sources) {
                finish(source, row);
            }
        });
        out
    })
}

/// Gaussian blur with spread `sigma`, using `ceil(2 * sigma)` taps on each side like `imageproc`.
///
/// # Panics
///
/// Panics when `sigma` is not positive or larger than 64.
#[must_use]
pub fn gaussian_blur<P>(image: &ImageBuffer<P, Vec<u8>>, sigma: f32) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    gaussian_blur_radius(image, sigma, default_radius(sigma))
}

/// [`gaussian_blur_radius`] into an existing picture of the size of `image`. Every pixel of `out` is written;
/// the bytes equal those of [`gaussian_blur_radius`].
///
/// With up to 16 taps on each side (a window of at most 33) the call allocates no picture: its only scratch is
/// a ring of `2 * radius + 1` rows for each thread at work, freed before it returns. A wider window still
/// builds the pictures of [`gaussian_blur_radius`] and copies the result.
///
/// # Panics
///
/// Panics when `sigma` is not positive, `radius` is larger than 128, or `out` has not the size of `image`.
pub fn gaussian_blur_radius_into<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    sigma: f32,
    radius: u32,
    out: &mut ImageBuffer<P, Vec<u8>>,
) where
    P: Pixel<Subpixel = u8>,
{
    let weights = checked_weights(sigma, radius);
    assert_eq!(
        out.dimensions(),
        image.dimensions(),
        "a blur writes a picture of the size of its source"
    );
    let (w, h) = image.dimensions();
    let channels = usize::from(P::CHANNEL_COUNT);
    let row_len = w as usize * channels;
    let len = row_len * h as usize;
    if len == 0 {
        return;
    }
    let (raw, bytes) = (&image.as_raw()[..len], &mut (**out)[..len]);
    gaussian_bytes_into(raw, (row_len, channels), &weights, bytes);
}

/// [`gaussian_bytes`] into `out`, which has the length of `raw`. Compiled once, in this crate, as that one is.
#[inline(never)]
fn gaussian_bytes_into(raw: &[u8], shape: (usize, usize), weights: &[u16], out: &mut [u8]) {
    if !fixed::blur_bytes_into(raw, shape, weights, out) {
        out.copy_from_slice(&separable_bytes(raw, shape, weights));
    }
}

/// [`gaussian_blur`] into an existing picture of the size of `image`; the bytes equal those of
/// [`gaussian_blur`].
///
/// [`gaussian_blur`] returns a new picture for every call, which the caller frees. A program that blurs
/// frame after frame pays for that memory each time: on Linux, glibc gives the memory of pictures freed on a
/// thread other than the main one back to the system once enough of it is free, and the next call takes a
/// page fault for every 4 KB of it again (a warp followed by a blur of a 1920x1080 RGBA frame: 4031 faults
/// a call, about the time of both kernels together on hosted x86_64 machines). Keeping `out` between calls
/// avoids it. The library keeps
/// no memory of its own between calls: what is held is `out`, 4 bytes for an RGBA pixel (8.3 MB at
/// 1920x1080, 33.2 MB at 3840x2160), for as long as the caller keeps it.
///
/// Up to `sigma = 8.0` the call allocates no picture, see [`gaussian_blur_radius_into`].
///
/// # Panics
///
/// Panics when `sigma` is not positive or larger than 64, or `out` has not the size of `image`.
///
/// # Examples
///
/// ```
/// use image::RgbaImage;
/// use oxipix_imgproc::blur::gaussian_blur_into;
/// use oxipix_imgproc::warp::warp_affine_into;
///
/// let shift = [1.0, 0.0, 2.0, 0.0, 1.0, 0.0];
/// // Both pictures are made once and written by every frame.
/// let (mut warped, mut blurred) = (RgbaImage::new(64, 48), RgbaImage::new(64, 48));
/// for frame in [RgbaImage::new(64, 48), RgbaImage::new(64, 48)] {
///     warp_affine_into(&frame, &shift, &mut warped);
///     gaussian_blur_into(&warped, 1.4, &mut blurred);
/// }
/// ```
pub fn gaussian_blur_into<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    sigma: f32,
    out: &mut ImageBuffer<P, Vec<u8>>,
) where
    P: Pixel<Subpixel = u8>,
{
    gaussian_blur_radius_into(image, sigma, default_radius(sigma), out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::{GrayImage, Luma, Rgb, RgbImage};
    use rstest::rstest;

    #[cfg(feature = "parallel")]
    #[test]
    fn a_blur_inside_a_pool_equals_one_outside() {
        let image = GrayImage::from_fn(700, 500, |x, y| Luma([(x * 7 + y * 13) as u8]));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("a pool");
        assert_eq!(
            pool.install(|| gaussian_blur(&image, 1.4)),
            gaussian_blur(&image, 1.4)
        );
    }

    /// Exact blur in f64 with replicated edges and the given real-valued taps.
    fn reference(image: &GrayImage, taps: &[f64]) -> Vec<f64> {
        let (w, h) = (i64::from(image.width()), i64::from(image.height()));
        let r = taps.len() as i64 / 2;
        let at = |x: i64, y: i64| {
            f64::from(
                image
                    .get_pixel(x.clamp(0, w - 1) as u32, y.clamp(0, h - 1) as u32)
                    .0[0],
            )
        };
        let across: Vec<f64> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                taps.iter()
                    .enumerate()
                    .map(|(t, k)| k * at(x + t as i64 - r, y))
                    .sum()
            })
            .collect();
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                taps.iter()
                    .enumerate()
                    .map(|(t, k)| k * across[((y + t as i64 - r).clamp(0, h - 1) * w + x) as usize])
                    .sum()
            })
            .collect()
    }

    fn close(got: &GrayImage, want: &[f64], tolerance: f64) {
        for (g, w) in got.as_raw().iter().zip(want) {
            assert!((f64::from(*g) - w).abs() <= tolerance, "{g} vs {w}");
        }
    }

    #[rstest]
    #[case(1)]
    #[case(2)]
    #[case(5)]
    fn box_blur_is_the_window_mean(#[case] radius: u32) {
        let image = noise(29, 17, 5);
        let taps = vec![1.0 / f64::from(2 * radius + 1); 2 * radius as usize + 1];
        close(&box_blur(&image, radius), &reference(&image, &taps), 1.01);
    }

    #[rstest]
    #[case(0.8, 2)]
    #[case(1.1, 2)]
    #[case(1.4, 3)]
    #[case(3.0, 6)]
    fn gaussian_blur_follows_the_exact_kernel(#[case] sigma: f32, #[case] radius: u32) {
        let image = noise(33, 21, 9);
        let weights = gaussian_weights(sigma, radius);
        assert_eq!(weights.iter().map(|w| u32::from(*w)).sum::<u32>(), 256);
        let taps: Vec<f64> = weights.iter().map(|w| f64::from(*w) / 256.0).collect();
        close(
            &gaussian_blur_radius(&image, sigma, radius),
            &reference(&image, &taps),
            1.01,
        );
        assert_eq!(
            gaussian_blur(&image, sigma),
            gaussian_blur_radius(&image, sigma, (2.0 * sigma).ceil() as u32)
        );
    }

    /// The path of the small windows alone.
    fn small<P: Pixel<Subpixel = u8>>(
        image: &ImageBuffer<P, Vec<u8>>,
        weights: &[u16],
    ) -> Option<ImageBuffer<P, Vec<u8>>> {
        fixed::blur(image, weights, Threads::Shared, &|_, _| {})
    }

    /// The ring kernels give the bytes of the general path, on one thread and with every band handed out: the
    /// windows of up to 9 taps and those of 11 to 33, whose number of taps the kernel learns at run time.
    #[rstest]
    fn windows_of_up_to_33_taps_equal_the_general_path(
        #[values(1, 2, 3, 4, 5, 6, 11, 16)] radius: u32,
        #[values(0.1, 1.1, 2.5, 9.0)] sigma: f32,
        #[values((1, 1), (2, 7), (9, 3), (8, 1), (37, 41), (40, 9), (72, 9), (72, 90), (129, 70))]
        size: (u32, u32),
    ) {
        let grey = noise(size.0, size.1, 11);
        let rgb = RgbImage::from_fn(size.0, size.1, |x, y| {
            let v = grey.get_pixel(x, y).0[0];
            Rgb([v, 255 - v, v / 3])
        });
        let weights = gaussian_weights(sigma, radius);
        let want = separable(&rgb, &weights);
        assert_eq!(small(&rgb, &weights), Some(want));
        let banded = || small(&grey, &weights);
        let threaded = crate::rows::with_min_elements(0, banded);
        assert_eq!(threaded, Some(separable(&grey, &weights)));
    }

    /// A picture of the pixel type `P` whose bytes are all different from the blurred ones around them.
    fn busy<P: Pixel<Subpixel = u8>>(w: u32, h: u32, seed: u8) -> ImageBuffer<P, Vec<u8>> {
        let len = w as usize * h as usize * usize::from(P::CHANNEL_COUNT);
        let bytes = (0..len).map(|i| (i * 37 + i / 7 * 11) as u8 ^ seed);
        ImageBuffer::from_raw(w, h, bytes.collect()).expect("size")
    }

    /// `gaussian_blur_radius_into` over a picture full of other bytes equals the allocating form.
    fn into_equals_new<P: Pixel<Subpixel = u8>>((w, h): (u32, u32), sigma: f32, radius: u32)
    where
        ImageBuffer<P, Vec<u8>>: PartialEq + std::fmt::Debug,
    {
        let image = busy::<P>(w, h, 0);
        let mut out = busy::<P>(w, h, 0xa5);
        gaussian_blur_radius_into(&image, sigma, radius, &mut out);
        assert_eq!(out, gaussian_blur_radius(&image, sigma, radius));
        // A second source into the same picture leaves nothing of the first.
        let other = busy::<P>(w, h, 0x3c);
        gaussian_blur_radius_into(&other, sigma, radius, &mut out);
        assert_eq!(out, gaussian_blur_radius(&other, sigma, radius));
    }

    #[rstest]
    fn the_into_form_writes_the_bytes_of_the_allocating_form(
        #[values(1, 2, 3, 4, 5, 9, 16, 17)] radius: u32,
        #[values(0.6, 1.4, 4.0)] sigma: f32,
        #[values((1, 1), (2, 7), (9, 3), (8, 1), (37, 41), (129, 70))] size: (u32, u32),
    ) {
        into_equals_new::<Luma<u8>>(size, sigma, radius);
        into_equals_new::<image::LumaA<u8>>(size, sigma, radius);
        into_equals_new::<Rgb<u8>>(size, sigma, radius);
        into_equals_new::<image::Rgba<u8>>(size, sigma, radius);
        // With every band handed out, as for a large picture.
        crate::rows::with_min_elements(0, || into_equals_new::<Rgb<u8>>(size, sigma, radius));
    }

    #[rstest]
    #[case(0.5)]
    #[case(1.4)]
    #[case(2.0)]
    #[case(3.0)]
    #[case(8.5)]
    fn gaussian_blur_into_equals_gaussian_blur(#[case] sigma: f32) {
        let image = busy::<image::Rgba<u8>>(131, 67, 0);
        let mut out = busy::<image::Rgba<u8>>(131, 67, 0xa5);
        gaussian_blur_into(&image, sigma, &mut out);
        assert_eq!(out, gaussian_blur(&image, sigma));
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn a_blur_into_a_kept_picture_inside_a_pool_equals_one_outside() {
        let image = busy::<image::Rgba<u8>>(700, 500, 0);
        let want = gaussian_blur(&image, 1.4);
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("a pool");
        let mut out = busy::<image::Rgba<u8>>(700, 500, 0xa5);
        for _ in 0..3 {
            pool.install(|| gaussian_blur_into(&image, 1.4, &mut out));
            assert_eq!(out, want);
        }
    }

    #[rstest]
    #[case(0, 3)]
    #[case(3, 0)]
    #[case(0, 0)]
    fn an_empty_picture_is_blurred_into_an_empty_one(#[case] w: u32, #[case] h: u32) {
        let mut out = GrayImage::new(w, h);
        gaussian_blur_into(&GrayImage::new(w, h), 1.4, &mut out);
        assert!(out.as_raw().is_empty());
    }

    #[test]
    fn other_windows_leave_the_destination_of_the_small_path_alone() {
        let image = noise(12, 5, 1);
        let mut out = vec![7u8; 60];
        for weights in [gaussian_weights(1.0, 0), gaussian_weights(9.0, 17)] {
            assert!(!fixed::blur_bytes_into(
                image.as_raw(),
                (12, 1),
                &weights,
                &mut out
            ));
        }
        assert_eq!(out, vec![7u8; 60]);
    }

    #[rstest]
    #[case((4, 5), 1.0, 1)]
    #[case((5, 4), 1.0, 5)]
    #[case((4, 4), 0.0, 1)]
    #[case((4, 4), 1.0, 129)]
    #[should_panic]
    fn a_destination_of_another_size_or_invalid_parameters_panic(
        #[case] size: (u32, u32),
        #[case] sigma: f32,
        #[case] radius: u32,
    ) {
        let mut out = GrayImage::new(size.0, size.1);
        gaussian_blur_radius_into(&GrayImage::new(4, 4), sigma, radius, &mut out);
    }

    #[test]
    fn windows_over_33_taps_and_empty_ones_take_the_general_path() {
        let image = noise(12, 5, 1);
        assert_eq!(small(&image, &gaussian_weights(1.0, 0)), None);
        assert_eq!(small(&image, &gaussian_weights(9.0, 17)), None);
        assert_eq!(
            small(&GrayImage::new(0, 3), &gaussian_weights(9.0, 17)),
            None
        );
        let empty = GrayImage::new(0, 3);
        assert_eq!(small(&empty, &gaussian_weights(3.0, 5)), Some(empty));
    }

    #[test]
    fn colour_pictures_are_blurred_per_channel() {
        let grey = noise(19, 11, 3);
        let rgb = RgbImage::from_fn(19, 11, |x, y| {
            let v = grey.get_pixel(x, y).0[0];
            Rgb([v, 255 - v, 7])
        });
        let blurred = box_blur(&rgb, 2);
        let red = GrayImage::from_fn(19, 11, |x, y| Luma([blurred.get_pixel(x, y).0[0]]));
        assert_eq!(red, box_blur(&grey, 2));
        assert!(blurred.pixels().all(|p| p.0[2] == 7));
    }

    #[test]
    fn flat_pictures_stay_flat_and_empty_ones_are_returned() {
        let flat = GrayImage::from_pixel(9, 9, Luma([123]));
        assert_eq!(gaussian_blur(&flat, 1.5), flat);
        assert_eq!(box_blur(&flat, 128), flat);
        let empty = GrayImage::new(0, 3);
        assert_eq!(box_blur(&empty, 2), empty);
        assert_eq!(gaussian_blur_radius(&empty, 3.0, 9), empty);
    }

    #[rstest]
    #[case(0.0, 1)]
    #[case(-1.0, 1)]
    #[case(1.0, 129)]
    #[should_panic]
    fn invalid_parameters_panic(#[case] sigma: f32, #[case] radius: u32) {
        let _ = gaussian_blur_radius(&GrayImage::new(4, 4), sigma, radius);
    }

    #[test]
    #[should_panic(expected = "at most")]
    fn a_huge_box_radius_panics() {
        let _ = box_blur(&GrayImage::new(4, 4), 129);
    }
}
