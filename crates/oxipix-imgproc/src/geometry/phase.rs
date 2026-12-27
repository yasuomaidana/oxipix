//! Translation between two pictures by phase correlation, with the answer of `cv::phaseCorrelate`.
//!
//! Both pictures are multiplied by a separable Hann window, so the picture edges do not leak into the
//! spectrum, and padded with zeros to sizes whose only prime factors are 2, 3 and 5 (OpenCV's
//! `getOptimalDFTSize`). The cross-power spectrum
//! `F(b) * conj(F(a)) / |F(b) * conj(F(a))|` is transformed back; for a pure shift it is a single sharp peak
//! at the shift. As in OpenCV, the shift is the weighted centroid of the 5 x 5 correlation values around the
//! highest one, and the response is their sum. The transforms are those of the crate's `fft` module,
//! multithreaded with the `parallel` feature. The module needs the feature `fft` (on by default).

use crate::fft;
use image::GrayImage;
use num_complex::Complex;
use std::sync::Mutex;

/// The translation found by [`phase_correlate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shift {
    /// Columns that `b`'s content lies to the right of `a`'s (negative: to the left).
    pub dx: f64,
    /// Rows that `b`'s content lies below `a`'s (negative: above).
    pub dy: f64,
    /// Sum of the 5 x 5 normalised correlation values around the peak (`cv::phaseCorrelate`'s `response`):
    /// about 1 for a clean shift (it can slightly exceed 1) and near 0 when the pictures are unrelated.
    pub response: f64,
}

/// The smallest size at or above `n` that only has the prime factors 2, 3 and 5.
fn smooth_size(n: usize) -> usize {
    let smooth = |mut m: usize| {
        for p in [2, 3, 5] {
            while m.is_multiple_of(p) {
                m /= p;
            }
        }
        m == 1
    };
    (n..)
        .find(|m| smooth(*m))
        .expect("a power of two is always smooth")
}

/// Hann window of `n` samples, `0.5 (1 - cos(2 pi i / (n - 1)))`.
///
/// `cv::createHanningWindow` is the square root of this (separable) window. Its weaker taper moves the
/// recorded mosaic drift of a smooth periodic texture from the true 2 px to 1 px (OpenCV gives the same 1),
/// so the full Hann window is kept; the shifts then differ from OpenCV's by up to about 0.02 px.
fn hann(n: usize) -> Vec<f64> {
    (0..n)
        .map(|i| match n {
            1 => 1.0,
            _ => 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / (n - 1) as f64).cos()),
        })
        .collect()
}

/// `fill(y, row)` for [`fft::forward`]: row `y` of `image` times the separable window `wx` x `wy`, and
/// zero beyond the picture's width.
fn windowed_rows<'a>(
    image: &'a GrayImage,
    (wx, wy): (&'a [f64], &'a [f64]),
) -> impl Fn(usize, &mut [f32]) + Sync + 'a {
    let w = image.width() as usize;
    move |y, row| {
        let src = &image.as_raw()[y * w..(y + 1) * w];
        for ((o, v), x) in row.iter_mut().zip(src).zip(wx) {
            *o = f32::from(*v) * (wy[y] * x) as f32;
        }
        row[w..].fill(0.0);
    }
}

/// `F(b) * conj(F(a)) / |F(b) * conj(F(a))|`, zero where the product vanishes.
fn normalised_cross(fb: Complex<f32>, fa: Complex<f32>) -> Complex<f32> {
    let product = fb * fa.conj();
    let power = product.norm_sqr();
    if power > 1e-18 {
        product * power.sqrt().recip()
    } else {
        product * 0.0
    }
}

/// Largest value of `row`, in eight independent lanes so the loop vectorises.
fn row_max(row: &[f32]) -> f32 {
    let mut lanes = [f32::NEG_INFINITY; 8];
    let (chunks, rest) = row.as_chunks::<8>();
    for chunk in chunks {
        for (lane, v) in lanes.iter_mut().zip(chunk) {
            *lane = lane.max(*v);
        }
    }
    rest.iter()
        .chain(&lanes)
        .fold(f32::NEG_INFINITY, |m, v| m.max(*v))
}

/// The highest value seen so far and its index; ties go to the lower index, so the order rows arrive in does
/// not matter.
fn offer(best: &Mutex<(f32, usize)>, y: usize, width: usize, row: &[f32]) {
    let max = row_max(row);
    let at = y * width + row.iter().position(|v| *v == max).unwrap_or(0);
    let mut best = best.lock().expect("no panics while the lock is held");
    if max > best.0 || (max == best.0 && at < best.1) {
        *best = (max, at);
    }
}

/// Index `i` of a cyclic axis of `n` cells on the mirrored, centred axis that `cv::phaseCorrelate` scans, and
/// back: `(n / 2 - i) mod n`.
fn mirror(i: usize, n: usize) -> usize {
    (n / 2 + n - i) % n
}

/// OpenCV's estimate around `peak`: the weighted centroid of the (clamped) 5 x 5 window of the centred surface,
/// measured from its centre. The sum of the window is the response; an all-zero surface means no shift.
fn centroid(plane: &[f32], (pw, ph): (usize, usize), peak: usize) -> Shift {
    let (sx, sy) = (mirror(peak % pw, pw), mirror(peak / pw, ph));
    let (mut sum, mut mx, mut my) = (0.0f64, 0.0f64, 0.0f64);
    for y in sy.saturating_sub(2)..=(sy + 2).min(ph - 1) {
        let row = &plane[mirror(y, ph) * pw..][..pw];
        for x in sx.saturating_sub(2)..=(sx + 2).min(pw - 1) {
            let v = f64::from(row[mirror(x, pw)]);
            (sum, mx, my) = (sum + v, mx + x as f64 * v, my + y as f64 * v);
        }
    }
    if sum == 0.0 {
        return Shift {
            dx: 0.0,
            dy: 0.0,
            response: 0.0,
        };
    }
    let total = sum + f64::EPSILON;
    Shift {
        dx: (pw / 2) as f64 - mx / total,
        dy: (ph / 2) as f64 - my / total,
        response: sum,
    }
}

/// How far `b`'s content is displaced from `a`'s, so that `b(x, y) ~ a(x - dx, y - dy)`.
///
/// The estimator is that of `cv::phaseCorrelate(a, b, window)` (padding, normalisation, 5 x 5 weighted
/// centroid and `response`), and given the same `window` the answers agree. The window here is the full Hann
/// window, while `cv::createHanningWindow` gives its square root; with that window OpenCV's shifts differ from
/// these by up to about 0.02 px. One more deliberate difference: OpenCV measures from `n / 2.0`, which adds
/// half a pixel on an axis whose padded size is odd; here the centre is the cell the zero shift lands on, so a
/// whole-pixel shift comes back whole for every size. Returns `None` when the pictures differ in size or are
/// empty. An all-zero correlation (for example two black pictures) gives no shift and a zero
/// response.
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::phase::phase_correlate;
///
/// let scene = GrayImage::from_fn(80, 60, |x, y| Luma([((x * 37 + y * 91 + x * y) % 251) as u8]));
/// let a = image::imageops::crop_imm(&scene, 8, 8, 48, 40).to_image();
/// let b = image::imageops::crop_imm(&scene, 5, 8, 48, 40).to_image(); // content moved 3 columns right
/// let shift = phase_correlate(&a, &b).unwrap();
/// assert!((shift.dx - 3.0).abs() < 0.3 && shift.dy.abs() < 0.3);
/// ```
#[must_use]
pub fn phase_correlate(a: &GrayImage, b: &GrayImage) -> Option<Shift> {
    let (w, h) = (a.width() as usize, a.height() as usize);
    if a.dimensions() != b.dimensions() || w == 0 || h == 0 {
        return None;
    }
    let (pw, ph) = (smooth_size(w), smooth_size(h));
    let (wx, wy) = (hann(w), hann(h));
    let spectrum_a = fft::forward(pw, ph, h, windowed_rows(a, (&wx, &wy)));
    let spectrum_b = fft::forward(pw, ph, h, windowed_rows(b, (&wx, &wy)));
    let scale = 1.0 / (pw * ph) as f32;
    let best = Mutex::new((f32::NEG_INFINITY, usize::MAX));
    let correlation = fft::inverse(
        spectrum_b,
        (pw, ph),
        scale,
        |first, band| {
            for (fb, fa) in band.iter_mut().zip(&spectrum_a[first * ph..]) {
                *fb = normalised_cross(*fb, *fa);
            }
        },
        |y, row| offer(&best, y, pw, row),
    );
    let peak = best
        .into_inner()
        .expect("no panics while the lock is held")
        .1;
    Some(centroid(&correlation, (pw, ph), peak))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::{Luma, imageops::crop_imm};
    use rstest::rstest;

    /// `a` and `b` are windows of one scene, `b` taken `(sx, sy)` up and to the left so its content moves by it.
    fn pair(size: (u32, u32), (sx, sy): (i32, i32)) -> (GrayImage, GrayImage) {
        let scene = noise(size.0 + 20, size.1 + 20, 5);
        let at = |dx: i32, dy: i32| {
            crop_imm(&scene, (10 + dx) as u32, (10 + dy) as u32, size.0, size.1).to_image()
        };
        (at(0, 0), at(-sx, -sy))
    }

    #[rstest]
    #[case((1, 0))]
    #[case((0, 2))]
    #[case((3, -2))]
    #[case((-1, 1))]
    #[case((-3, 0))]
    #[case((0, 0))]
    fn integer_shifts_are_recovered(#[case] shift: (i32, i32)) {
        for size in [(64, 48), (45, 31)] {
            let (a, b) = pair(size, shift);
            let found = phase_correlate(&a, &b).unwrap();
            assert!(
                (found.dx - f64::from(shift.0)).abs() < 0.1,
                "{size:?} {shift:?} {found:?}"
            );
            assert!(
                (found.dy - f64::from(shift.1)).abs() < 0.1,
                "{size:?} {shift:?} {found:?}"
            );
            assert!(found.response > 0.05);
        }
    }

    #[rstest]
    #[case(4, 6, 5)]
    #[case(1, 6, 2)]
    #[case(0, 3, 1)]
    #[case(0, 1, 0)]
    fn the_centred_axis_mirrors_and_back(#[case] i: usize, #[case] n: usize, #[case] want: usize) {
        assert_eq!(mirror(i, n), want);
        assert_eq!(mirror(mirror(i, n), n), i);
    }

    #[test]
    fn the_first_of_equal_maxima_wins() {
        let best = Mutex::new((f32::NEG_INFINITY, usize::MAX));
        offer(&best, 1, 4, &[0.0, 2.0, 2.0, 1.0]);
        offer(&best, 0, 4, &[2.0, 0.0, 0.0, 0.0]);
        offer(&best, 2, 4, &[1.0; 4]);
        assert_eq!(best.into_inner().unwrap(), (2.0, 0));
        assert_eq!(
            row_max(&[1.0, 5.0, 2.0, 3.0, 0.0, 9.0, 4.0, 4.0, 7.5, 8.0]),
            9.0
        );
    }

    #[test]
    fn mismatched_empty_flat_and_thin_pictures() {
        let a = noise(10, 10, 1);
        assert!(phase_correlate(&a, &noise(10, 11, 1)).is_none());
        assert!(phase_correlate(&GrayImage::new(0, 0), &GrayImage::new(0, 0)).is_none());
        // As in OpenCV, a flat picture keeps its windowed spectrum: no shift, response 0.8787 at 16 x 16.
        let flat = GrayImage::from_pixel(16, 16, Luma([90]));
        let found = phase_correlate(&flat, &flat).unwrap();
        assert!(found.dx.abs() < 1e-6 && found.dy.abs() < 1e-6);
        assert!((found.response - 0.8787).abs() < 1e-3, "{found:?}");
        // Black pictures correlate to nothing at all: no shift (OpenCV would answer the centre, 8 x 8).
        let black = GrayImage::new(16, 16);
        let found = phase_correlate(&black, &black).unwrap();
        assert_eq!((found.dx, found.dy, found.response), (0.0, 0.0, 0.0));
        let (thin_a, thin_b) = (noise(2, 20, 4), noise(2, 20, 4));
        assert_eq!(phase_correlate(&thin_a, &thin_b).unwrap().dx, 0.0);
        let line = (
            GrayImage::from_pixel(1, 1, Luma([5])),
            GrayImage::from_pixel(1, 1, Luma([9])),
        );
        assert!(phase_correlate(&line.0, &line.1).is_some());
    }
}
