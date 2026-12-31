//! Sharpening: unsharp mask and the 4-neighbour Laplacian sharpen.
//!
//! Both are one fused pass over whole rows in 8.8 fixed point, so the compiler vectorises them and no
//! intermediate `f32` or `i16` plane is built. The unsharp mask sharpens every row right after
//! [`gaussian_blur`](super::blur::gaussian_blur) has blurred it, in the same buffer; the Laplacian sharpen reads three
//! neighbouring rows directly (picture edges repeat the nearest pixel). Rows run on the rayon pool with the `parallel`
//! feature.

use super::blur::gaussian_blur_then;
use crate::rows::for_each_band;
use image::{GrayImage, ImageBuffer, Pixel};

/// `amount` in 8.8 fixed point.
fn fixed(amount: f32) -> i32 {
    (amount * 256.0).round().clamp(-1.0e6, 1.0e6) as i32
}

/// `value + (delta * q) / 256`, rounded and saturated to a byte.
#[inline(always)]
fn add_scaled(value: u8, delta: i32, q: i32) -> u8 {
    (i32::from(value) + ((delta * q + 128) >> 8)).clamp(0, 255) as u8
}

/// Unsharp mask: `src + amount * (src - blur)` where `|src - blur| >= threshold`, otherwise `src`.
///
/// `blur` is [`gaussian_blur`](super::blur::gaussian_blur) with spread `sigma`, which uses `ceil(2 * sigma)` taps on
/// each side (OpenCV's `GaussianBlur` with `Size(0, 0)` uses about `3 * sigma`, so the blur is slightly narrower).
/// `amount` is in 1/256 steps; zero returns the picture unchanged. `threshold` keeps flat, noisy areas from being
/// sharpened. Works on every channel of any 8-bit pixel type.
///
/// # Panics
///
/// Panics when `sigma` is not positive or larger than 64.
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::sharpen::unsharp_mask;
///
/// let edge = GrayImage::from_fn(16, 4, |x, _| Luma([if x < 8 { 60 } else { 180 }]));
/// let sharp = unsharp_mask(&edge, 1.0, 1.0, 0);
/// // The dark side of the edge gets darker and the bright side brighter.
/// assert!(sharp.get_pixel(7, 1).0[0] < 60);
/// assert!(sharp.get_pixel(8, 1).0[0] > 180);
/// ```
#[must_use]
pub fn unsharp_mask<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    sigma: f32,
    amount: f32,
    threshold: u8,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let q = fixed(amount);
    let threshold = u32::from(threshold);
    gaussian_blur_then(image, sigma, move |source, row| {
        unsharp_row(source, row, q, threshold);
    })
}

/// One row of the unsharp mask, from the row `source` and its blur in `row`.
///
/// `q` and `threshold` are passed by value: read through a reference they could be bytes of `row` as far as the compiler
/// knows, and the loop would not be vectorised.
#[inline(always)]
fn unsharp_row(source: &[u8], row: &mut [u8], q: i32, threshold: u32) {
    for (o, &s) in row.iter_mut().zip(source) {
        let d = i32::from(s) - i32::from(*o);
        *o = if d.unsigned_abs() < threshold {
            s
        } else {
            add_scaled(s, d, q)
        };
    }
}

/// One row of `src - strength * laplacian`, from the row above, the row itself and the row below.
fn laplacian_row(rows: [&[u8]; 3], q: i32, out: &mut [u8]) {
    let [up, mid, down] = rows;
    let w = mid.len();
    let at = |x: usize, left: u8, right: u8| {
        let lap = i32::from(up[x]) + i32::from(down[x]) + i32::from(left) + i32::from(right)
            - 4 * i32::from(mid[x]);
        add_scaled(mid[x], -lap, q)
    };
    out[0] = at(0, mid[0], mid[1.min(w - 1)]);
    out[w - 1] = at(w - 1, mid[w.saturating_sub(2)], mid[w - 1]);
    if w > 2 {
        for x in 1..w - 1 {
            out[x] = at(x, mid[x - 1], mid[x + 1]);
        }
    }
}

/// Laplacian sharpen: `src - strength * laplacian(src)` with the kernel `[[0 1 0] [1 -4 1] [0 1 0]]`.
///
/// `strength = 1` is the classic `[[0 -1 0] [-1 5 -1] [0 -1 0]]` sharpening kernel. Picture edges repeat the
/// nearest pixel.
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::sharpen::laplacian_sharpen;
///
/// let img = GrayImage::from_fn(9, 9, |x, y| Luma([if x == 4 && y == 4 { 120 } else { 100 }]));
/// let out = laplacian_sharpen(&img, 1.0);
/// assert_eq!(out.get_pixel(4, 4).0[0], 200);
/// assert_eq!(out.get_pixel(0, 0).0[0], 100);
/// ```
#[must_use]
pub fn laplacian_sharpen(image: &GrayImage, strength: f32) -> GrayImage {
    let (w, h) = (image.width() as usize, image.height() as usize);
    if w == 0 || h == 0 {
        return image.clone();
    }
    let q = fixed(strength);
    let raw = image.as_raw();
    let mut out = vec![0u8; raw.len()];
    for_each_band(&mut out, w, |first, band| {
        for (k, row) in band.chunks_exact_mut(w).enumerate() {
            let y = first + k;
            let line = |y: usize| &raw[y * w..][..w];
            let rows = [line(y.saturating_sub(1)), line(y), line((y + 1).min(h - 1))];
            laplacian_row(rows, q, row);
        }
    });
    GrayImage::from_raw(image.width(), image.height(), out).expect("same length as the input")
}

#[cfg(test)]
mod tests {
    use super::super::blur::gaussian_blur;
    use super::*;
    use crate::testing::noise;
    use image::{Luma, Rgb, RgbImage};
    use rstest::rstest;

    /// Per-pixel f32 laplacian sharpen with explicit edge clamping.
    fn naive_laplacian(image: &GrayImage, strength: f32) -> GrayImage {
        let (w, h) = (image.width() as i32, image.height() as i32);
        let px = |x: i32, y: i32| {
            f32::from(image.as_raw()[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize])
        };
        GrayImage::from_fn(w as u32, h as u32, |x, y| {
            let (x, y) = (x as i32, y as i32);
            let lap = px(x - 1, y) + px(x + 1, y) + px(x, y - 1) + px(x, y + 1) - 4.0 * px(x, y);
            Luma([(px(x, y) - strength * lap).round().clamp(0.0, 255.0) as u8])
        })
    }

    fn worst(a: &[u8], b: &[u8]) -> u8 {
        a.iter()
            .zip(b)
            .map(|(p, q)| p.abs_diff(*q))
            .max()
            .unwrap_or(0)
    }

    #[rstest]
    #[case(1.0)]
    #[case(0.5)]
    #[case(2.25)]
    #[case(-0.7)]
    #[case(0.0)]
    fn laplacian_sharpen_matches_the_naive_formula(#[case] strength: f32) {
        for (w, h) in [(17, 11), (2, 5), (1, 4), (6, 1), (1, 1)] {
            let image = noise(w, h, 3);
            let out = laplacian_sharpen(&image, strength);
            assert!(
                worst(&out, &naive_laplacian(&image, strength)) <= 1,
                "{w}x{h} strength {strength}"
            );
        }
    }

    #[test]
    fn strength_one_is_exact_and_zero_is_the_identity() {
        let image = noise(23, 9, 8);
        assert_eq!(
            worst(
                &laplacian_sharpen(&image, 1.0),
                &naive_laplacian(&image, 1.0)
            ),
            0
        );
        assert_eq!(laplacian_sharpen(&image, 0.0), image);
    }

    /// Per-pixel unsharp formula on top of the same blur.
    fn naive_unsharp<P: Pixel<Subpixel = u8>>(
        image: &ImageBuffer<P, Vec<u8>>,
        sigma: f32,
        amount: f32,
        threshold: u8,
    ) -> Vec<u8> {
        let blurred = gaussian_blur(image, sigma);
        image
            .as_raw()
            .iter()
            .zip(blurred.as_raw())
            .map(|(&s, &b)| {
                let d = f32::from(s) - f32::from(b);
                if d.abs() < f32::from(threshold) {
                    s
                } else {
                    (f32::from(s) + amount * d).round().clamp(0.0, 255.0) as u8
                }
            })
            .collect()
    }

    #[rstest]
    #[case(1.0, 1.0, 0)]
    #[case(1.6, 0.5, 4)]
    #[case(0.8, 2.5, 0)]
    #[case(2.0, -0.5, 1)]
    fn unsharp_mask_matches_the_naive_formula(
        #[case] sigma: f32,
        #[case] amount: f32,
        #[case] threshold: u8,
    ) {
        let grey = noise(40, 25, 6);
        assert!(
            worst(
                unsharp_mask(&grey, sigma, amount, threshold).as_raw(),
                &naive_unsharp(&grey, sigma, amount, threshold)
            ) <= 1
        );
        let rgb = RgbImage::from_fn(33, 21, |x, y| {
            Rgb([grey.get_pixel(x, y).0[0], (x * 7) as u8, (y * 11) as u8])
        });
        assert!(
            worst(
                unsharp_mask(&rgb, sigma, amount, threshold).as_raw(),
                &naive_unsharp(&rgb, sigma, amount, threshold)
            ) <= 1
        );
    }

    /// Sharpening row by row gives the bytes of blurring the whole picture first, for small windows and for others.
    #[rstest]
    fn rows_equal_a_pass_over_the_blurred_picture(
        #[values(0.4, 1.0, 2.0, 2.1, 5.0, 9.0)] sigma: f32,
        #[values((1, 1), (3, 40), (61, 45))] (w, h): (u32, u32),
        #[values(0, usize::MAX)] min: usize,
    ) {
        let image = noise(w, h, 12);
        let mut want = gaussian_blur(&image, sigma).into_raw();
        unsharp_row(image.as_raw(), &mut want, fixed(1.2), 2);
        let got = crate::rows::with_min_elements(min, || unsharp_mask(&image, sigma, 1.2, 2));
        assert_eq!(got.into_raw(), want);
    }

    #[test]
    fn nothing_changes_for_zero_amount_flat_pictures_or_a_high_threshold() {
        let image = noise(30, 20, 2);
        assert_eq!(unsharp_mask(&image, 1.2, 0.0, 0), image);
        assert_eq!(unsharp_mask(&image, 1.2, 3.0, 255), image);
        let flat = GrayImage::from_pixel(12, 12, Luma([77]));
        assert_eq!(unsharp_mask(&flat, 1.0, 5.0, 0), flat);
    }

    #[test]
    fn empty_pictures_are_returned_as_they_are() {
        let empty = GrayImage::new(0, 0);
        // 5, 13 and 37 taps: the kernel of the small windows, that of the wide ones, and the general path.
        for sigma in [1.0, 3.0, 9.0] {
            for (w, h) in [(0, 0), (0, 5), (5, 0)] {
                let sharp = unsharp_mask(&GrayImage::new(w, h), sigma, 1.0, 0);
                assert_eq!(sharp.dimensions(), (w, h));
            }
        }
        assert_eq!(laplacian_sharpen(&empty, 1.0).dimensions(), (0, 0));
        assert_eq!(
            laplacian_sharpen(&GrayImage::new(5, 0), 1.0).dimensions(),
            (5, 0)
        );
    }
}
