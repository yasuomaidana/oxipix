//! Translation between two pictures by phase correlation (`cv::phaseCorrelate`).
//!
//! Both pictures lose their mean and are multiplied by a Hann window, so the picture edges do not leak into the
//! spectrum. The cross-power spectrum `F(b) * conj(F(a)) / |F(b) * conj(F(a))|` is transformed back; for a pure
//! shift it is a single sharp peak at the shift. The peak is refined to a fraction of a pixel with a parabola
//! through it and its two neighbours. The transforms are those of [`template`](crate::imgproc::template). The
//! windowed pictures are padded with zeros to sizes whose only prime factors are 2, 3 and 5, which the FFT
//! handles several times faster than awkward (for example prime) sizes.

use crate::imgproc::template::{forward, inverse};
use image::GrayImage;

/// The translation found by [`phase_correlate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shift {
    /// Columns that `b`'s content lies to the right of `a`'s (negative: to the left).
    pub dx: f64,
    /// Rows that `b`'s content lies below `a`'s (negative: above).
    pub dy: f64,
    /// Height of the correlation peak, about 1 for a clean shift and near 0 when the pictures are unrelated.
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

/// `image` minus its mean, times a separable Hann window, in the top-left corner of a zero `pw` x `ph`
/// row-major `f32` plane.
fn windowed(image: &GrayImage, (pw, ph): (usize, usize)) -> Vec<f32> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let hann = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|i| match n {
                1 => 1.0,
                _ => 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (n - 1) as f32).cos(),
            })
            .collect()
    };
    let (wx, wy) = (hann(w), hann(h));
    let mean = image.as_raw().iter().map(|v| f32::from(*v)).sum::<f32>() / (w * h) as f32;
    let mut plane = vec![0.0f32; pw * ph];
    for ((row, out), y) in image
        .as_raw()
        .chunks_exact(w)
        .zip(plane.chunks_exact_mut(pw))
        .zip(&wy)
    {
        for ((v, o), x) in row.iter().zip(out).zip(&wx) {
            *o = (f32::from(*v) - mean) * x * y;
        }
    }
    plane
}

/// Sub-pixel offset of the vertex of the parabola through three equally spaced samples around the middle one.
fn parabola(before: f32, at: f32, after: f32) -> f64 {
    let denominator = before - 2.0 * at + after;
    if denominator == 0.0 {
        return 0.0;
    }
    (0.5 * f64::from(before - after) / f64::from(denominator)).clamp(-0.5, 0.5)
}

/// The signed shift of cell `index` of a cyclic axis of `n` cells, refined with its neighbours in `plane`
/// (`stride` apart).
fn axis_shift(plane: &[f32], index: usize, (n, stride): (usize, usize), at: usize) -> f64 {
    let whole = if index > n / 2 {
        index as f64 - n as f64
    } else {
        index as f64
    };
    if n < 3 {
        return whole;
    }
    let neighbour = |i: usize| plane[at - index * stride + i * stride];
    whole
        + parabola(
            neighbour((index + n - 1) % n),
            plane[at],
            neighbour((index + 1) % n),
        )
}

/// How far `b`'s content is displaced from `a`'s, so that `b(x, y) ~ a(x - dx, y - dy)`.
///
/// Returns `None` when the pictures differ in size or are empty. Unrelated or flat pictures give a shift near
/// zero with a small `response`.
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix::imgproc::phase::phase_correlate;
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
    let spectrum_a = forward(&mut windowed(a, (pw, ph)), pw, ph);
    let spectrum_b = forward(&mut windowed(b, (pw, ph)), pw, ph);
    let cross = spectrum_b
        .iter()
        .zip(&spectrum_a)
        .map(|(fb, fa)| {
            let product = fb * fa.conj();
            let power = product.norm_sqr();
            if power > 1e-18 {
                product * power.sqrt().recip()
            } else {
                product * 0.0
            }
        })
        .collect();
    let correlation = inverse(cross, pw, ph);
    let (peak, value) = correlation
        .iter()
        .enumerate()
        .fold(
            (0, f32::MIN),
            |best, (i, v)| if *v > best.1 { (i, *v) } else { best },
        );
    let (px, py) = (peak % pw, peak / pw);
    Some(Shift {
        dx: axis_shift(&correlation, px, (pw, 1), peak),
        dy: axis_shift(&correlation, py, (ph, pw), peak),
        response: f64::from(value),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgproc::testing::noise;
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
                (found.dx - f64::from(shift.0)).abs() < 0.3,
                "{size:?} {shift:?} {found:?}"
            );
            assert!(
                (found.dy - f64::from(shift.1)).abs() < 0.3,
                "{size:?} {shift:?} {found:?}"
            );
            assert!(found.response > 0.05);
        }
    }

    #[test]
    fn mismatched_empty_flat_and_thin_pictures() {
        let a = noise(10, 10, 1);
        assert!(phase_correlate(&a, &noise(10, 11, 1)).is_none());
        assert!(phase_correlate(&GrayImage::new(0, 0), &GrayImage::new(0, 0)).is_none());
        let flat = GrayImage::from_pixel(16, 16, Luma([90]));
        let found = phase_correlate(&flat, &flat).unwrap();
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
