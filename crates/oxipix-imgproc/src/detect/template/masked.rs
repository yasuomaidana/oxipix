//! Masked template matching by FFT: the same four weighted-mask scores as
//! `imageproc::template_matching::match_template_with_mask`, in `O(N log N)`.
//!
//! Each mask pixel `M` weights the pixel difference or product by `M^2` (using raw `u8` mask values,
//! matching `imageproc`, unlike OpenCV's binary thresholding of `CV_8U` masks). Internally the mask is
//! divided by its maximum value `m_max` so every FFT input stays well scaled in `f32`, and the exact
//! `m_max^2` factor is restored in `f64`.
//!
//! Shifting the picture and template by the picture mean `mu1` before transforming keeps the `f32`
//! transforms precise:
//!
//! - `I' = I - mu1`, `T' = T - mu1`, `Q' = I'^2 - mean(I'^2)`
//! - `sum ((T - I) * M_hat)^2 = sum I'^2 M_hat^2 - 2 sum I' (T' M_hat^2) + sum (T' M_hat)^2`
//! - `sum I^2 M_hat^2 = sum I'^2 M_hat^2 + 2 mu1 sum I' M_hat^2 + mu1^2 sum M_hat^2`
//! - `sum I T M_hat^2 = sum I' (T' M_hat^2) + mu1 sum I' M_hat^2 + mu1 sum T' M_hat^2 + mu1^2 sum M_hat^2`

use super::matching::{PARALLEL_FROM, correlate_spectra, fast_len, mean, over, shifted_rows};
use super::{Method, Scores};
use crate::fft;
use image::{GrayImage, ImageBuffer};

/// Precomputed mask-weighted template sums in normalized (`M_hat = M / m_max`) coordinates.
#[derive(Clone, Copy)]
struct MaskTerms {
    /// `m_max^2`, converting normalized sums back to `imageproc`'s raw `u8` mask scale.
    scale: f64,
    /// Mean of the picture (`mu1`).
    mu1: f64,
    /// Mean of `(I - mu1)^2` (`mu2`).
    mu2: f64,
    /// `sum M_hat^2`.
    s_m: f64,
    /// `sum (T - mu1) * M_hat^2`.
    s_tm: f64,
    /// `sum T * M_hat^2`.
    s_tm_raw: f64,
    /// `sum (T - mu1)^2 * M_hat^2`.
    c_shifted: f64,
    /// `sum T^2 * M_hat^2`.
    c_raw: f64,
}

impl MaskTerms {
    fn new(template: &GrayImage, mask: &GrayImage, m_max: u8, mu1: f64, mu2: f64) -> Self {
        let m_max_f = f64::from(m_max);
        let inv = 1.0 / m_max_f;
        let mut s_m = 0.0;
        let mut s_tm = 0.0;
        let mut s_tm_raw = 0.0;
        let mut c_shifted = 0.0;
        let mut c_raw = 0.0;
        for (&t, &m) in template.as_raw().iter().zip(mask.as_raw()) {
            let tf = f64::from(t);
            let td = tf - mu1;
            let mh = f64::from(m) * inv;
            let m2 = mh * mh;
            s_m += m2;
            s_tm += td * m2;
            s_tm_raw += tf * m2;
            c_shifted += td * td * m2;
            c_raw += tf * tf * m2;
        }
        Self {
            scale: m_max_f * m_max_f,
            mu1,
            mu2,
            s_m,
            s_tm,
            s_tm_raw,
            c_shifted,
            c_raw,
        }
    }
}

fn mean_sq_shifted(image: &GrayImage, shift: f32) -> f32 {
    let total: f64 = image
        .as_raw()
        .iter()
        .map(|&p| {
            let d = f64::from(f32::from(p) - shift);
            d * d
        })
        .sum();
    (total / image.as_raw().len() as f64) as f32
}

fn sq_shifted_rows(
    image: &GrayImage,
    mu1: f32,
    mu2: f32,
) -> impl Fn(usize, &mut [f32]) + Sync + '_ {
    let w = image.width() as usize;
    move |y, row| {
        let src = &image.as_raw()[y * w..(y + 1) * w];
        for (d, &s) in row.iter_mut().zip(src) {
            let v = f32::from(s) - mu1;
            *d = v * v - mu2;
        }
        row[w..].fill(0.0);
    }
}

fn mask_sq_rows(mask: &GrayImage, inv_max: f32) -> impl Fn(usize, &mut [f32]) + Sync + '_ {
    let w = mask.width() as usize;
    move |y, row| {
        let src = &mask.as_raw()[y * w..(y + 1) * w];
        for (d, &m) in row.iter_mut().zip(src) {
            let mh = f32::from(m) * inv_max;
            *d = mh * mh;
        }
        row[w..].fill(0.0);
    }
}

fn weighted_template_rows<'a>(
    template: &'a GrayImage,
    mask: &'a GrayImage,
    shift: f32,
    inv_max: f32,
) -> impl Fn(usize, &mut [f32]) + Sync + 'a {
    let w = template.width() as usize;
    move |y, row| {
        let t_row = &template.as_raw()[y * w..(y + 1) * w];
        let m_row = &mask.as_raw()[y * w..(y + 1) * w];
        for ((d, &t), &m) in row.iter_mut().zip(t_row).zip(m_row) {
            let mh = f32::from(m) * inv_max;
            *d = (f32::from(t) - shift) * mh * mh;
        }
        row[w..].fill(0.0);
    }
}

/// Correlation planes produced by FFT.
struct Planes {
    /// `sum I' (T' M_hat^2)` (or `sum I' (T M_hat^2)` for unnormalized `Ccorr`).
    corr_it: Vec<f32>,
    /// `sum (I'^2 - mu2) M_hat^2`, absent for unnormalized `Ccorr`.
    corr_i2: Option<Vec<f32>>,
    /// `sum I' M_hat^2`, present for normalized methods.
    corr_i: Option<Vec<f32>>,
    /// Stride of each plane in floats.
    stride: usize,
}

fn ccorr_planes(
    image: &GrayImage,
    template: &GrayImage,
    mask: &GrayImage,
    mu1: f32,
    inv_max: f32,
    size: (usize, usize),
) -> Planes {
    let (width, height) = size;
    let fa = fft::forward(
        width,
        height,
        image.height() as usize,
        shifted_rows(image, mu1),
    );
    let ft = fft::forward(
        width,
        height,
        template.height() as usize,
        weighted_template_rows(template, mask, 0.0, inv_max),
    );
    let corr_it = correlate_spectra(fa, &ft, size, false);
    Planes {
        corr_it,
        corr_i2: None,
        corr_i: None,
        stride: width,
    }
}

fn full_planes(
    image: &GrayImage,
    template: &GrayImage,
    mask: &GrayImage,
    (mu1, mu2, inv_max): (f32, f32, f32),
    need_mean: bool,
    size: (usize, usize),
) -> Planes {
    let (width, height) = size;
    let ih = image.height() as usize;
    let th = template.height() as usize;
    let fa = fft::forward(width, height, ih, shifted_rows(image, mu1));
    let fq = fft::forward(width, height, ih, sq_shifted_rows(image, mu1, mu2));
    let ft = fft::forward(
        width,
        height,
        th,
        weighted_template_rows(template, mask, mu1, inv_max),
    );
    let fm = fft::forward(width, height, th, mask_sq_rows(mask, inv_max));
    let corr_it = correlate_spectra(ft, &fa, size, true);
    let corr_i2 = correlate_spectra(fq, &fm, size, false);
    let corr_i = need_mean.then(|| correlate_spectra(fa, &fm, size, false));
    Planes {
        corr_it,
        corr_i2: Some(corr_i2),
        corr_i,
        stride: width,
    }
}

fn energy_and_corr(a_sh: f64, b_sh: f64, d_sh: f64, terms: MaskTerms) -> (f64, f64) {
    let mu1 = terms.mu1;
    let mu1_sq = mu1 * mu1 * terms.s_m;
    let e = (b_sh + 2.0 * mu1 * d_sh + mu1_sq).max(0.0) * terms.scale;
    let raw = (a_sh + mu1 * d_sh + mu1 * terms.s_tm + mu1_sq) * terms.scale;
    (e, raw)
}

fn score_cell(method: Method, a_sh: f64, b_sh: f64, d_sh: f64, terms: MaskTerms) -> f32 {
    let t = terms.c_raw * terms.scale;
    match method {
        Method::Ccorr => (terms.scale * (a_sh + terms.mu1 * terms.s_tm_raw)) as f32,
        Method::Sse => (terms.scale * (b_sh - 2.0 * a_sh + terms.c_shifted).max(0.0)) as f32,
        Method::SseNormalized => {
            let (e, _) = energy_and_corr(a_sh, b_sh, d_sh, terms);
            let sse = terms.scale * (b_sh - 2.0 * a_sh + terms.c_shifted).max(0.0);
            let score = if e * t > 0.0 { sse } else { e + t };
            over(score, (e * t).sqrt()) as f32
        }
        Method::CcorrNormalized => {
            let (e, raw) = energy_and_corr(a_sh, b_sh, d_sh, terms);
            let norm = (e * t).sqrt();
            (if norm > 0.0 { raw / norm } else { 0.0 }) as f32
        }
    }
}

fn score_row(method: Method, out: &mut [f32], planes: &Planes, y: usize, terms: MaskTerms) {
    let start = y * planes.stride;
    let end = start + out.len();
    let a_row = &planes.corr_it[start..end];
    let b_row = planes.corr_i2.as_deref().map(|p| &p[start..end]);
    let d_row = planes.corr_i.as_deref().map(|p| &p[start..end]);
    for (x, o) in out.iter_mut().enumerate() {
        let a_sh = f64::from(a_row[x]);
        let b_sh = b_row.map_or(0.0, |r| f64::from(r[x]) + terms.mu2 * terms.s_m);
        let d_sh = d_row.map_or(0.0, |r| f64::from(r[x]));
        *o = score_cell(method, a_sh, b_sh, d_sh, terms);
    }
}

fn valid_output_size(
    image: &GrayImage,
    template: &GrayImage,
    mask: &GrayImage,
) -> Option<(usize, usize)> {
    let ((w, h), (tw, th)) = (image.dimensions(), template.dimensions());
    let fits = tw > 0 && th > 0 && tw <= w && th <= h;
    (fits && mask.dimensions() == (tw, th)).then(|| ((w - tw + 1) as usize, (h - th + 1) as usize))
}

fn zero_scores(positions: usize, rows: usize) -> Option<Scores> {
    ImageBuffer::from_raw(
        positions as u32,
        rows as u32,
        vec![0.0f32; positions * rows],
    )
}

/// Scores of `template` against every window of `image` weighted by `mask`, or `None` when the template is
/// empty, larger than the picture, or `mask.dimensions() != template.dimensions()`. The result is
/// `(width - tw + 1) x (height - th + 1)`.
///
/// Follows the weighted-mask formulas of `imageproc::template_matching::match_template_with_mask` (raw `u8`
/// mask weights, so an all-`1` mask matches [`super::match_template`] and an all-`255` mask scales the
/// unnormalised methods by `255^2`):
///
/// - [`Method::Sse`]: `sum ((T - I) * M)^2`
/// - [`Method::SseNormalized`]: `sum ((T - I) * M)^2 / sqrt(sum (T * M)^2 * sum (I * M)^2)` (or the
///   unnormalised sum when the denominator is zero)
/// - [`Method::Ccorr`]: `sum (T * I * M^2)`
/// - [`Method::CcorrNormalized`]: `sum (T * I * M^2) / sqrt(sum (T * M)^2 * sum (I * M)^2)` (or `0.0` when
///   the denominator is zero)
///
/// An all-zero mask returns all zeros, and zero-energy windows or templates never produce `NaN` or `Inf`.
/// Needs the feature `fft` (on by default).
#[must_use]
pub fn match_template_with_mask(
    image: &GrayImage,
    template: &GrayImage,
    mask: &GrayImage,
    method: Method,
) -> Option<Scores> {
    let (positions, rows) = valid_output_size(image, template, mask)?;
    let (w, h) = (image.width() as usize, image.height() as usize);
    let m_max = mask.as_raw().iter().copied().max().unwrap_or(0);
    if m_max == 0 {
        return zero_scores(positions, rows);
    }
    let mu1 = mean(image);
    let mu2 = mean_sq_shifted(image, mu1);
    let terms = MaskTerms::new(template, mask, m_max, f64::from(mu1), f64::from(mu2));
    if terms.c_raw == 0.0 && matches!(method, Method::Ccorr | Method::CcorrNormalized) {
        return zero_scores(positions, rows);
    }
    let size = (fast_len(w), fast_len(h));
    let inv_max = 1.0 / f32::from(m_max);
    let planes = if method == Method::Ccorr {
        ccorr_planes(image, template, mask, mu1, inv_max, size)
    } else {
        let need_mean = matches!(method, Method::SseNormalized | Method::CcorrNormalized);
        full_planes(image, template, mask, (mu1, mu2, inv_max), need_mean, size)
    };
    let mut data = vec![0.0f32; positions * rows];
    crate::rows::for_each_band_from(PARALLEL_FROM, &mut data, positions, |first, band| {
        for (i, out) in band.chunks_exact_mut(positions).enumerate() {
            score_row(method, out, &planes, first + i, terms);
        }
    });
    ImageBuffer::from_raw(positions as u32, rows as u32, data)
}

#[cfg(test)]
mod tests {
    use super::super::match_template;
    use super::*;
    use crate::testing::noise;
    use image::Luma;
    use imageproc::template_matching::{
        MatchTemplateMethod, match_template_with_mask as ref_match_with_mask,
    };
    use rstest::rstest;

    fn to_ref_method(method: Method) -> MatchTemplateMethod {
        match method {
            Method::Sse => MatchTemplateMethod::SumOfSquaredErrors,
            Method::SseNormalized => MatchTemplateMethod::SumOfSquaredErrorsNormalized,
            Method::Ccorr => MatchTemplateMethod::CrossCorrelation,
            Method::CcorrNormalized => MatchTemplateMethod::CrossCorrelationNormalized,
        }
    }

    fn all_mask(tw: u32, th: u32, value: u8) -> GrayImage {
        GrayImage::from_pixel(tw, th, Luma([value]))
    }

    fn ellipse_mask(tw: u32, th: u32) -> GrayImage {
        let (cx, cy) = (tw as f64 / 2.0, th as f64 / 2.0);
        let (rx, ry) = (cx.max(1.0), cy.max(1.0));
        GrayImage::from_fn(tw, th, |x, y| {
            let dx = (x as f64 + 0.5 - cx) / rx;
            let dy = (y as f64 + 0.5 - cy) / ry;
            Luma([if dx * dx + dy * dy <= 1.0 { 255 } else { 0 }])
        })
    }

    fn checker_mask(tw: u32, th: u32) -> GrayImage {
        GrayImage::from_fn(tw, th, |x, y| {
            let inside = x >= tw / 4 && y >= th / 4;
            let val = if inside && (x + y) % 2 == 0 {
                (x * 17 + y * 31) as u8 | 1
            } else {
                0
            };
            Luma([val])
        })
    }

    fn assert_matches_ref(actual: &Scores, expected: &Scores) {
        assert_eq!(actual.dimensions(), expected.dimensions());
        let scale = expected
            .as_raw()
            .iter()
            .fold(1.0f64, |a, &v| a.max(f64::from(v).abs()));
        for (&a, &e) in actual.as_raw().iter().zip(expected.as_raw()) {
            assert!(a.is_finite(), "non-finite score {a} vs {e}");
            let (af, ef) = (f64::from(a), f64::from(e));
            assert!(
                (af - ef).abs() <= 5e-4 * scale,
                "{a} vs {e} (scale {scale}, diff {})",
                (af - ef).abs()
            );
        }
    }

    fn check_case(image: &GrayImage, template: &GrayImage, mask: &GrayImage, method: Method) {
        let actual = match_template_with_mask(image, template, mask, method).unwrap();
        let expected = ref_match_with_mask(image, template, to_ref_method(method), mask);
        assert_matches_ref(&actual, &expected);
    }

    #[rstest]
    #[case(all_mask(9, 7, 255))]
    #[case(all_mask(9, 7, 1))]
    #[case(ellipse_mask(9, 7))]
    #[case(checker_mask(9, 7))]
    #[case(all_mask(9, 7, 0))]
    fn matches_imageproc_across_methods(
        #[case] mask: GrayImage,
        #[values(
            Method::Sse,
            Method::SseNormalized,
            Method::Ccorr,
            Method::CcorrNormalized
        )]
        method: Method,
    ) {
        let (image, template) = (noise(37, 29, 7), noise(9, 7, 99));
        check_case(&image, &template, &mask, method);
    }

    #[rstest]
    fn unit_and_255_masks_relate_to_unmasked_match_template(
        #[values(
            Method::Sse,
            Method::SseNormalized,
            Method::Ccorr,
            Method::CcorrNormalized
        )]
        method: Method,
    ) {
        let (image, template) = (noise(33, 25, 11), noise(7, 5, 42));
        let unmasked = match_template(&image, &template, method).unwrap();
        let unit = match_template_with_mask(&image, &template, &all_mask(7, 5, 1), method).unwrap();
        assert_matches_ref(&unit, &unmasked);

        let full =
            match_template_with_mask(&image, &template, &all_mask(7, 5, 255), method).unwrap();
        let factor = match method {
            Method::Sse | Method::Ccorr => 255.0f32 * 255.0f32,
            Method::SseNormalized | Method::CcorrNormalized => 1.0,
        };
        let scaled = Scores::from_raw(
            unmasked.width(),
            unmasked.height(),
            unmasked.as_raw().iter().map(|&v| v * factor).collect(),
        )
        .unwrap();
        assert_matches_ref(&full, &scaled);
    }

    #[rstest]
    fn zero_energy_inputs_stay_finite_and_match_imageproc(
        #[values(
            Method::Sse,
            Method::SseNormalized,
            Method::Ccorr,
            Method::CcorrNormalized
        )]
        method: Method,
    ) {
        let (flat, tmpl, mask) = (GrayImage::new(10, 8), noise(4, 3, 5), ellipse_mask(4, 3));
        check_case(&flat, &tmpl, &mask, method);
        check_case(&noise(10, 8, 5), &GrayImage::new(4, 3), &mask, method);
        check_case(&flat, &GrayImage::new(4, 3), &mask, method);
    }

    #[rstest]
    #[case(10, 10, 0, 3, 0, 3)]
    #[case(10, 10, 3, 0, 3, 0)]
    #[case(4, 10, 5, 3, 5, 3)]
    #[case(10, 4, 3, 5, 3, 5)]
    #[case(10, 10, 4, 4, 3, 4)]
    #[case(10, 10, 4, 4, 4, 5)]
    fn invalid_sizes_return_none(
        #[case] w: u32,
        #[case] h: u32,
        #[case] tw: u32,
        #[case] th: u32,
        #[case] mw: u32,
        #[case] mh: u32,
    ) {
        let res = match_template_with_mask(
            &GrayImage::new(w, h),
            &GrayImage::new(tw, th),
            &GrayImage::new(mw, mh),
            Method::Sse,
        );
        assert!(res.is_none());
    }
}
