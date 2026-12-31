//! Matching by FFT: the same four scores as `imageproc::template_matching`, in `O(N log N)`.
//!
//! A direct search costs `positions x template pixels` multiply-adds. Here the cross-correlation of the
//! picture with the template comes from one product in the frequency domain, and the energy of every
//! window comes from integral images, so
//!
//! `sum (I - T)^2 = sum I^2 - 2 sum I T + sum T^2`
//!
//! is evaluated in `O(1)` per position. Both inputs are shifted by the picture mean before the transforms,
//! which cancels in the correlation and keeps the `f32` transforms precise.

use super::{Method, Scores};
use crate::fft;
use image::{GrayImage, ImageBuffer};
use num_complex::Complex;

/// Smallest length of at least `n` whose only prime factors are 2, 3 and 5 (fast transform sizes).
pub(super) fn fast_len(n: usize) -> usize {
    (n..)
        .find(|&m| {
            let mut rest = m;
            for p in [2, 3, 5] {
                while rest % p == 0 {
                    rest /= p;
                }
            }
            rest == 1
        })
        .expect("the search is unbounded")
}

/// `fill(y, row)` for [`fft::forward`]: row `y` of `image - shift`, zero beyond the picture's width.
pub(super) fn shifted_rows(
    image: &GrayImage,
    shift: f32,
) -> impl Fn(usize, &mut [f32]) + Sync + '_ {
    let w = image.width() as usize;
    move |y, row| {
        let src = &image.as_raw()[y * w..(y + 1) * w];
        for (d, s) in row.iter_mut().zip(src) {
            *d = f32::from(*s) - shift;
        }
        row[w..].fill(0.0);
    }
}

/// Inverse-transforms `lhs` after multiplying with `rhs`: `lhs * conj(rhs)`, or `rhs * conj(lhs)` when `swap`
/// is true (letting callers consume whichever spectrum is no longer needed).
pub(super) fn correlate_spectra(
    lhs: Vec<Complex<f32>>,
    rhs: &[Complex<f32>],
    size: (usize, usize),
    swap: bool,
) -> Vec<f32> {
    let (width, height) = size;
    let scale = 1.0 / (width * height) as f32;
    fft::inverse(
        lhs,
        size,
        scale,
        |first, band| {
            let other = &rhs[first * height..];
            if swap {
                band.iter_mut()
                    .zip(other)
                    .for_each(|(x, y)| *x = *y * x.conj());
            } else {
                band.iter_mut().zip(other).for_each(|(x, y)| *x *= y.conj());
            }
        },
        |_, _| {},
    )
}

/// `sum of (image - shift)(template - shift)` for every position, by one product in the frequency domain.
fn correlate(image: &GrayImage, template: &GrayImage, shift: f32) -> (Vec<f32>, usize) {
    let width = fast_len(image.width() as usize);
    let height = fast_len(image.height() as usize);
    let fa = fft::forward(
        width,
        height,
        image.height() as usize,
        shifted_rows(image, shift),
    );
    let fb = fft::forward(
        width,
        height,
        template.height() as usize,
        shifted_rows(template, shift),
    );
    let product = correlate_spectra(fa, &fb, (width, height), false);
    (product, width)
}

/// Output elements from which the score rows run on the pool: each takes a few nanoseconds, so a band of this
/// size lasts well over the cost of waking a worker.
pub(super) const PARALLEL_FROM: usize = 1 << 15;

/// Sums of the pixel values and of their squares over the template.
fn template_sums(template: &GrayImage) -> (f64, f64) {
    let (sum, square) = template.as_raw().iter().fold((0u64, 0u64), |(s, q), p| {
        let v = u64::from(*p);
        (s + v, q + v * v)
    });
    (sum as f64, square as f64)
}

pub(super) fn mean(image: &GrayImage) -> f32 {
    let total: u64 = image.as_raw().iter().map(|p| u64::from(*p)).sum();
    (total as f64 / image.as_raw().len() as f64) as f32
}

/// What the score of a window needs besides its correlation.
#[derive(Clone, Copy)]
struct Terms {
    /// The shift both pictures were given before the transforms.
    shift: f64,
    /// `shift * sum T - n * shift^2`, the part of `sum I T` that does not depend on the window.
    offset: f64,
    template_energy: f64,
}

/// Window sums of the pixel values and their squares for every position of one row of scores.
struct Windows {
    /// Sum over the template's rows of each column, and of its squares, for the current row of scores.
    columns: (Vec<u32>, Vec<u64>),
    /// The sums over the window at each position.
    windows: (Vec<u64>, Vec<u64>),
}

impl Windows {
    fn new(width: usize, positions: usize) -> Self {
        Self {
            columns: (vec![0; width], vec![0; width]),
            windows: (vec![0; positions], vec![0; positions]),
        }
    }

    /// Starts the column sums at rows `first..first + rows` of `pixels` (rows of `width`).
    fn start(&mut self, pixels: &[u8], width: usize, first: usize, rows: usize) {
        self.columns.0.fill(0);
        self.columns.1.fill(0);
        for row in pixels.chunks_exact(width).skip(first).take(rows) {
            for ((s, q), p) in self.columns.0.iter_mut().zip(&mut self.columns.1).zip(row) {
                let v = u32::from(*p);
                *s += v;
                *q += u64::from(v * v);
            }
        }
    }

    /// Moves the column sums down one row: `leaving` is the row they drop, `entering` the one they add.
    fn slide(&mut self, leaving: &[u8], entering: &[u8]) {
        let columns = self.columns.0.iter_mut().zip(&mut self.columns.1);
        for (((s, q), out), inn) in columns.zip(leaving).zip(entering) {
            let (out, inn) = (u32::from(*out), u32::from(*inn));
            *s = s.wrapping_add(inn).wrapping_sub(out);
            *q = q
                .wrapping_add(u64::from(inn * inn))
                .wrapping_sub(u64::from(out * out));
        }
    }

    /// The window sums at every position along the row, from the column sums and the template's width.
    fn across(&mut self, template_width: usize) {
        let ((s, q), (ws, wq)) = (&self.columns, &mut self.windows);
        let mut run = s[..template_width]
            .iter()
            .map(|v| u64::from(*v))
            .sum::<u64>();
        ws[0] = run;
        for (x, (inn, out)) in s[template_width..].iter().zip(s.iter()).enumerate() {
            run = run
                .wrapping_add(u64::from(*inn))
                .wrapping_sub(u64::from(*out));
            ws[x + 1] = run;
        }
        let mut run = q[..template_width].iter().sum::<u64>();
        wq[0] = run;
        for (x, (inn, out)) in q[template_width..].iter().zip(q.iter()).enumerate() {
            run = run.wrapping_add(*inn).wrapping_sub(*out);
            wq[x + 1] = run;
        }
    }
}

/// One row of scores from the correlations `corr` and the window sums, with `score` mapping the window's
/// `(raw correlation, energy)` to the result.
#[inline(always)]
fn finish_row(
    out: &mut [f32],
    corr: &[f32],
    windows: &(Vec<u64>, Vec<u64>),
    terms: Terms,
    score: impl Fn(f64, f64) -> f32,
) {
    let (ws, wq) = windows;
    let rows = out.iter_mut().zip(corr).zip(ws).zip(wq);
    for (((o, c), s), q) in rows {
        // sum I T from the shifted correlation: (I' + m)(T' + m) expanded.
        let raw = f64::from(*c) + terms.shift * (*s as f64) + terms.offset;
        *o = score(raw, *q as f64);
    }
}

/// Scores of `template` against every window of `image`, or `None` when the template is empty or larger
/// than the picture. The result is `(width - tw + 1) x (height - th + 1)`.
///
/// Needs the feature `fft` (on by default). There is no slower path without it: a direct sum rounds differently, so
/// the scores would depend on the feature.
#[must_use]
pub fn match_template(image: &GrayImage, template: &GrayImage, method: Method) -> Option<Scores> {
    let ((w, h), (tw, th)) = (image.dimensions(), template.dimensions());
    if tw == 0 || th == 0 || tw > w || th > h {
        return None;
    }
    let shift = mean(image);
    let (corr, corr_width) = correlate(image, template, shift);
    let (t_sum, t_square) = template_sums(template);
    let n = f64::from(tw) * f64::from(th);
    let m = f64::from(shift);
    let terms = Terms {
        shift: m,
        offset: m * t_sum - n * m * m,
        template_energy: t_square,
    };
    let (w, tw, th) = (w as usize, tw as usize, th as usize);
    let (positions, rows) = (w - tw + 1, h as usize - th + 1);
    let mut data = vec![0.0f32; positions * rows];
    crate::rows::for_each_band_from(PARALLEL_FROM, &mut data, positions, |first, band| {
        let mut windows = Windows::new(w, positions);
        windows.start(image.as_raw(), w, first, th);
        for (i, out) in band.chunks_exact_mut(positions).enumerate() {
            let y = first + i;
            if i > 0 {
                let (old, new) = (
                    &image.as_raw()[(y - 1) * w..y * w],
                    &image.as_raw()[(y + th - 1) * w..(y + th) * w],
                );
                windows.slide(old, new);
            }
            windows.across(tw);
            let corr = &corr[y * corr_width..y * corr_width + positions];
            score_row(method, out, corr, &windows.windows, terms);
        }
    });
    ImageBuffer::from_raw(positions as u32, rows as u32, data)
}

/// `value / norm`, or `value` itself when the norm is zero.
pub(super) fn over(value: f64, norm: f64) -> f64 {
    if norm > 0.0 { value / norm } else { value }
}

/// Squared error from the correlation and the energies. An all-zero window or template correlates to exactly 0;
/// the transform leaves rounding noise there.
fn squared_error(raw: f64, energy: f64, t: f64) -> f64 {
    let raw = if energy * t > 0.0 { raw } else { 0.0 };
    (energy - 2.0 * raw + t).max(0.0)
}

/// One row of scores for `method`.
fn score_row(
    method: Method,
    out: &mut [f32],
    corr: &[f32],
    windows: &(Vec<u64>, Vec<u64>),
    terms: Terms,
) {
    let t = terms.template_energy;
    match method {
        Method::Sse => finish_row(out, corr, windows, terms, |raw, e| {
            squared_error(raw, e, t) as f32
        }),
        Method::SseNormalized => finish_row(out, corr, windows, terms, |raw, e| {
            over(squared_error(raw, e, t), (e * t).sqrt()) as f32
        }),
        Method::Ccorr => finish_row(out, corr, windows, terms, |raw, e| {
            (if e * t > 0.0 { raw } else { 0.0 }) as f32
        }),
        Method::CcorrNormalized => finish_row(out, corr, windows, terms, |raw, e| {
            let norm = (e * t).sqrt();
            (if norm > 0.0 { raw / norm } else { 0.0 }) as f32
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use rstest::rstest;

    /// `(sum (T - I)^2, sum I^2, sum T^2, sum I T)` of one window, evaluated directly in f64.
    fn sums(image: &GrayImage, template: &GrayImage, at: (u32, u32)) -> (f64, f64, f64, f64) {
        let mut acc = (0.0, 0.0, 0.0, 0.0);
        for (u, v, t) in template.enumerate_pixels() {
            let i = f64::from(image.get_pixel(at.0 + u, at.1 + v).0[0]);
            let t = f64::from(t.0[0]);
            acc = (
                acc.0 + (t - i).powi(2),
                acc.1 + i * i,
                acc.2 + t * t,
                acc.3 + i * t,
            );
        }
        acc
    }

    /// The definition of every method, evaluated directly in f64.
    fn direct(image: &GrayImage, template: &GrayImage, method: Method) -> Vec<f64> {
        let ((w, h), (tw, th)) = (image.dimensions(), template.dimensions());
        let positions = (0..=h - th).flat_map(|y| (0..=w - tw).map(move |x| (x, y)));
        positions
            .map(|at| {
                let (sse, ii, tt, it) = sums(image, template, at);
                let norm = (ii * tt).sqrt();
                let div = |v: f64| if norm > 0.0 { v / norm } else { v };
                match method {
                    Method::Sse => sse,
                    Method::SseNormalized => div(sse),
                    Method::Ccorr => it,
                    Method::CcorrNormalized => div(it),
                }
            })
            .collect()
    }

    #[rstest]
    #[case(37, 29, 7, 5)]
    #[case(48, 30, 16, 16)]
    #[case(31, 17, 31, 17)]
    #[case(20, 20, 1, 1)]
    #[case(1, 1, 1, 1)]
    #[case(64, 9, 8, 3)]
    fn scores_match_the_definition(
        #[case] w: u32,
        #[case] h: u32,
        #[case] tw: u32,
        #[case] th: u32,
        #[values(
            Method::Sse,
            Method::SseNormalized,
            Method::Ccorr,
            Method::CcorrNormalized
        )]
        method: Method,
    ) {
        let (image, template) = (noise(w, h, 7), noise(tw, th, 99));
        let fast = match_template(&image, &template, method).unwrap();
        let slow = direct(&image, &template, method);
        assert_eq!(fast.dimensions(), (w - tw + 1, h - th + 1));
        let scale = slow.iter().fold(1.0f64, |a, v| a.max(v.abs()));
        for (f, s) in fast.as_raw().iter().zip(&slow) {
            assert!(
                (f64::from(*f) - s).abs() <= 2e-4 * scale,
                "{f} vs {s} (scale {scale})"
            );
        }
    }

    #[test]
    fn the_best_match_is_where_the_template_was_cut() {
        let image = noise(60, 40, 3);
        let template = image::imageops::crop_imm(&image, 21, 13, 12, 9).to_image();
        let scores = match_template(&image, &template, Method::Sse).unwrap();
        let best = scores
            .enumerate_pixels()
            .min_by(|a, b| a.2.0[0].total_cmp(&b.2.0[0]))
            .unwrap();
        assert_eq!((best.0, best.1), (21, 13));
        assert!(best.2.0[0] < 1.0);
    }

    #[test]
    fn flat_pictures_have_no_norm_and_keep_the_raw_score() {
        let flat = GrayImage::new(8, 8);
        let scores = match_template(&flat, &GrayImage::new(3, 3), Method::SseNormalized).unwrap();
        assert!(scores.iter().all(|v| *v == 0.0));
    }

    #[rstest]
    #[case(10, 10, 0, 3)]
    #[case(10, 10, 3, 0)]
    #[case(4, 10, 5, 3)]
    #[case(10, 4, 3, 5)]
    fn a_template_that_does_not_fit_has_no_scores(
        #[case] w: u32,
        #[case] h: u32,
        #[case] tw: u32,
        #[case] th: u32,
    ) {
        let template = GrayImage::new(tw, th);
        assert!(match_template(&GrayImage::new(w, h), &template, Method::Sse).is_none());
    }

    #[rstest]
    #[case(1, 1)]
    #[case(7, 8)]
    #[case(13, 15)]
    #[case(451, 480)]
    fn fast_lengths_only_have_small_prime_factors(#[case] n: usize, #[case] want: usize) {
        assert_eq!(fast_len(n), want);
    }
}
