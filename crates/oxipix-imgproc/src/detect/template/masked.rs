//! Masked template matching by FFT: the same four weighted-mask scores as
//! `imageproc::template_matching::match_template_with_mask`, in `O(N log N)`.
//!
//! Each mask pixel `M` weights the pixel difference or product by `M^2` (using raw `u8` mask values,
//! matching `imageproc`, unlike OpenCV's binary thresholding of `CV_8U` masks). Internally the mask is
//! divided by its maximum value `m_max` so every FFT input stays well scaled in `f32`, and the exact
//! `m_max^2` factor is restored in `f64`.
//!
//! Shifting the picture and template by the picture mean `mu1` before transforming keeps the `f32`
//! transforms precise, and DFT linearity fuses the `Sse` correlation and squared-energy terms into a
//! single inverse FFT. Large images are split into balanced overlap-save tiles processed independently
//! across threads so every tile FFT stays cache-resident.

use super::matching::{PARALLEL_FROM, fast_len, over};
use super::{Method, Scores};
use crate::fft;
use image::{GrayImage, ImageBuffer};
use num_complex::Complex;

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
        let (mut s_m, mut s_tm_raw, mut c_shifted, mut c_raw) = (0.0, 0.0, 0.0, 0.0);
        for (&t, &m) in template.as_raw().iter().zip(mask.as_raw()) {
            let tf = f64::from(t);
            let td = tf - mu1;
            let mh = f64::from(m) * inv;
            let m2 = mh * mh;
            s_m += m2;
            s_tm_raw += tf * m2;
            c_shifted += td * td * m2;
            c_raw += tf * tf * m2;
        }
        Self {
            scale: m_max_f * m_max_f,
            mu1,
            mu2,
            s_m,
            s_tm_raw,
            c_shifted,
            c_raw,
        }
    }
}

/// Computes `(mean(I), mean((I - mu1)^2))` in a single chunked integer pass.
fn image_moments(image: &GrayImage) -> (f32, f32) {
    let pixels = image.as_raw();
    let (mut sum, mut sum_sq) = (0u64, 0u64);
    for chunk in pixels.chunks(4096) {
        let (mut s, mut q) = (0u32, 0u32);
        for &p in chunk {
            let v = u32::from(p);
            s += v;
            q += v * v;
        }
        sum += u64::from(s);
        sum_sq += u64::from(q);
    }
    let n = pixels.len() as f64;
    let mu1 = sum as f64 / n;
    let mu2 = (sum_sq as f64 / n - mu1 * mu1).max(0.0);
    (mu1 as f32, mu2 as f32)
}

const fn is_ccorr(method: Method) -> bool {
    matches!(method, Method::Ccorr | Method::CcorrNormalized)
}

const fn is_normalized(method: Method) -> bool {
    matches!(method, Method::SseNormalized | Method::CcorrNormalized)
}

fn crop_rows<'a>(
    image: &'a GrayImage,
    (x0, y0, src_w): (usize, usize, usize),
    map: impl Fn(u8) -> f32 + Sync + 'a,
) -> impl Fn(usize, &mut [f32]) + Sync + 'a {
    let w = image.width() as usize;
    move |y, row| {
        let start = (y0 + y) * w + x0;
        let src = &image.as_raw()[start..start + src_w];
        row.iter_mut().zip(src).for_each(|(d, &s)| *d = map(s));
        row[src_w..].fill(0.0);
    }
}

fn shifted_crop_rows(
    image: &GrayImage,
    crop: (usize, usize, usize),
    shift: f32,
) -> impl Fn(usize, &mut [f32]) + Sync + '_ {
    crop_rows(image, crop, move |s| f32::from(s) - shift)
}

fn sq_shifted_crop_rows(
    image: &GrayImage,
    crop: (usize, usize, usize),
    mu1: f32,
    mu2: f32,
) -> impl Fn(usize, &mut [f32]) + Sync + '_ {
    crop_rows(image, crop, move |s| {
        let v = f32::from(s) - mu1;
        v * v - mu2
    })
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

/// Fuses `fq * conj(fm) - 2 * fa * conj(ft)` in place into `fq` for SSE methods.
fn fuse_sse_slice(
    fq: &mut [Complex<f32>],
    fa: &[Complex<f32>],
    ft: &[Complex<f32>],
    fm: &[Complex<f32>],
) {
    for (((q, a), t), m) in fq.iter_mut().zip(fa).zip(ft).zip(fm) {
        *q = *q * m.conj() - *a * t.conj() * 2.0;
    }
}

/// Multiplies `fa` in place by `conj(ft)` for cross-correlation methods.
fn fuse_ccorr_slice(fa: &mut [Complex<f32>], ft: &[Complex<f32>]) {
    for (a, t) in fa.iter_mut().zip(ft) {
        *a *= t.conj();
    }
}

/// Computes `(fq + 2 * mu1 * fa) * conj(fm)` into `out` for window energy normalization.
fn combine_energy_slice(
    out: &mut [Complex<f32>],
    fa: &[Complex<f32>],
    fq: &[Complex<f32>],
    fm: &[Complex<f32>],
    mu1: f32,
) {
    let two_mu1 = 2.0 * mu1;
    for (((o, a), q), m) in out.iter_mut().zip(fa).zip(fq).zip(fm) {
        *o = (*q + *a * two_mu1) * m.conj();
    }
}

/// Converts fused primary and optional energy samples into one output score.
fn score_cell_fused(method: Method, primary: f64, energy_val: f64, terms: MaskTerms) -> f32 {
    let t = terms.c_raw * terms.scale;
    let e = (energy_val + (terms.mu1 * terms.mu1 + terms.mu2) * terms.s_m).max(0.0) * terms.scale;
    let sse = terms.scale * (primary + terms.mu2 * terms.s_m + terms.c_shifted).max(0.0);
    let raw = terms.scale * (primary + terms.mu1 * terms.s_tm_raw);
    match method {
        Method::Ccorr => raw as f32,
        Method::Sse => sse as f32,
        Method::SseNormalized => {
            let score = if e * t > 0.0 { sse } else { e + t };
            over(score, (e * t).sqrt()) as f32
        }
        Method::CcorrNormalized => {
            let norm = (e * t).sqrt();
            (if norm > 0.0 { raw / norm } else { 0.0 }) as f32
        }
    }
}

fn score_row_fused(
    method: Method,
    out: &mut [f32],
    primary: &[f32],
    energy: Option<&[f32]>,
    terms: MaskTerms,
) {
    if let Some(e_row) = energy {
        for ((o, &p), &e) in out.iter_mut().zip(primary).zip(e_row) {
            *o = score_cell_fused(method, f64::from(p), f64::from(e), terms);
        }
    } else {
        for (o, &p) in out.iter_mut().zip(primary) {
            *o = score_cell_fused(method, f64::from(p), 0.0, terms);
        }
    }
}

/// Smallest even 2-3-5 smooth integer at least `n` (or `1` when `n <= 1`).
fn even_fast_len(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        2 * fast_len(n.div_ceil(2))
    }
}

/// Returns `(tile_len, step, count)` for balanced overlap-save tiling along one axis.
fn axis_tiling(len: usize, t: usize) -> (usize, usize, usize) {
    let out = len - t + 1;
    let target = (t * 5).clamp(640, 1024).max(t * 2);
    if len <= target {
        return (even_fast_len(len), out, 1);
    }
    let tiles = out.div_ceil(target - t + 1);
    let step = out.div_ceil(tiles);
    (even_fast_len(step + t - 1), step, tiles)
}

/// Precomputed spectra shared by the untiled and tiled paths.
struct TemplateSpectra {
    ft: Vec<Complex<f32>>,
    fm: Option<Vec<Complex<f32>>>,
}

fn compute_untiled(job: &TileJob<'_>, size: (usize, usize), data: &mut [f32], pos: usize) {
    let (width, height) = size;
    let (w, h) = (job.image.width() as usize, job.image.height() as usize);
    let (mu1, mu2) = (job.terms.mu1 as f32, job.terms.mu2 as f32);
    let (m, ft, fm) = (job.method, &job.spectra.ft[..], job.spectra.fm.as_deref());
    let fa = fft::forward(
        width,
        height,
        h,
        shifted_crop_rows(job.image, (0, 0, w), mu1),
    );
    let fq = (m != Method::Ccorr)
        .then(|| sq_shifted_crop_rows(job.image, (0, 0, w), mu1, mu2))
        .map(|fill| fft::forward(width, height, h, fill));
    let energy = is_normalized(m).then(|| {
        let (fm, fq_ref) = (fm.unwrap(), fq.as_deref().unwrap());
        let prep = |first: usize, band: &mut [Complex<f32>]| {
            let r = first * height..first * height + band.len();
            combine_energy_slice(band, &fa[r.clone()], &fq_ref[r.clone()], &fm[r], mu1);
        };
        fft::inverse(
            vec![Complex::default(); fa.len()],
            size,
            job.fft_scale,
            prep,
            |_, _| {},
        )
    });
    let (buf, fa_ref) = if is_ccorr(m) {
        (fa, Vec::new())
    } else {
        (fq.unwrap(), fa)
    };
    let prep = |first: usize, band: &mut [Complex<f32>]| {
        let r = first * height..first * height + band.len();
        if is_ccorr(m) {
            fuse_ccorr_slice(band, &ft[r]);
        } else {
            fuse_sse_slice(band, &fa_ref[r.clone()], &ft[r.clone()], &fm.unwrap()[r]);
        }
    };
    let primary = fft::inverse(buf, size, job.fft_scale, prep, |_, _| {});
    crate::rows::for_each_band_from(PARALLEL_FROM, data, pos, |first, band| {
        for (i, out) in band.chunks_exact_mut(pos).enumerate() {
            let off = (first + i) * width;
            let e_row = energy.as_deref().map(|e| &e[off..off + pos]);
            score_row_fused(m, out, &primary[off..off + pos], e_row, job.terms);
        }
    });
}

/// Output view of one overlap-save tile: disjoint mutable row slices in the final score image.
struct TileOut<'a> {
    x0: usize,
    y0: usize,
    valid_w: usize,
    valid_h: usize,
    rows_out: Vec<&'a mut [f32]>,
}

/// Per-worker reusable buffers for tiled FFT evaluation.
struct TileScratch {
    ws: fft::Workspace,
    spec_a: Vec<Complex<f32>>,
    spec_q: Vec<Complex<f32>>,
    spec_e: Vec<Complex<f32>>,
    energy: Vec<f32>,
}

impl TileScratch {
    fn new(tile_w: usize, tile_h: usize, method: Method, max_energy: usize) -> Self {
        let ws = fft::Workspace::new(tile_w, tile_h);
        let len = ws.spectrum_len();
        let (q_len, e_len) = (
            if method != Method::Ccorr { len } else { 0 },
            if is_normalized(method) { len } else { 0 },
        );
        let z = Complex::default();
        Self {
            ws,
            spec_a: vec![z; len],
            spec_q: vec![z; q_len],
            spec_e: vec![z; e_len],
            energy: vec![0.0f32; if e_len > 0 { max_energy } else { 0 }],
        }
    }
}

fn build_tiles(
    data: &mut [f32],
    (pos, rows): (usize, usize),
    (sx, sy): (usize, usize),
    (nt_x, nt_y): (usize, usize),
) -> Vec<TileOut<'_>> {
    let mut tiles = Vec::with_capacity(nt_x * nt_y);
    let mut rest = data;
    for ty in 0..nt_y {
        let (y0, vh) = (ty * sy, (rows - ty * sy).min(sy));
        let (strip, next) = rest.split_at_mut(vh * pos);
        rest = next;
        let mut by_x: Vec<_> = (0..nt_x).map(|_| Vec::with_capacity(vh)).collect();
        for mut row in strip.chunks_exact_mut(pos) {
            for (tx, out_rows) in by_x.iter_mut().enumerate() {
                let (part, tail) = row.split_at_mut((pos - tx * sx).min(sx));
                out_rows.push(part);
                row = tail;
            }
        }
        for (tx, rows_out) in by_x.into_iter().enumerate() {
            let (x0, vw) = (tx * sx, (pos - tx * sx).min(sx));
            tiles.push(TileOut {
                x0,
                y0,
                valid_w: vw,
                valid_h: vh,
                rows_out,
            });
        }
    }
    tiles
}

/// Immutable parameters shared across all tiles in one call.
struct TileJob<'a> {
    image: &'a GrayImage,
    template_size: (usize, usize),
    spectra: &'a TemplateSpectra,
    method: Method,
    fft_scale: f32,
    terms: MaskTerms,
}

fn process_tile(s: &mut TileScratch, tile: &mut TileOut<'_>, job: &TileJob<'_>) {
    let ((tw, th), (vw, vh)) = (job.template_size, (tile.valid_w, tile.valid_h));
    let (mu1, mu2) = (job.terms.mu1 as f32, job.terms.mu2 as f32);
    let (src_h, crop) = (vh + th - 1, (tile.x0, tile.y0, vw + tw - 1));
    let (m, ft, fm) = (job.method, &job.spectra.ft[..], job.spectra.fm.as_deref());
    s.ws.forward_into(
        src_h,
        &mut s.spec_a,
        shifted_crop_rows(job.image, crop, mu1),
    );
    if m != Method::Ccorr {
        s.ws.forward_into(
            src_h,
            &mut s.spec_q,
            sq_shifted_crop_rows(job.image, crop, mu1, mu2),
        );
    }
    let has_e = is_normalized(m);
    if has_e {
        combine_energy_slice(&mut s.spec_e, &s.spec_a, &s.spec_q, fm.unwrap(), mu1);
        let energy = &mut s.energy;
        s.ws.inverse_rows(&mut s.spec_e, vh, job.fft_scale, |y, row| {
            energy[y * vw..(y + 1) * vw].copy_from_slice(&row[..vw]);
        });
    }
    let primary = if is_ccorr(m) {
        fuse_ccorr_slice(&mut s.spec_a, ft);
        &mut s.spec_a
    } else {
        fuse_sse_slice(&mut s.spec_q, &s.spec_a, ft, fm.unwrap());
        &mut s.spec_q
    };
    let (energy, rows_out) = (&s.energy, &mut tile.rows_out);
    s.ws.inverse_rows(primary, vh, job.fft_scale, |y, row| {
        let e_row = has_e.then(|| &energy[y * vw..(y + 1) * vw]);
        score_row_fused(m, rows_out[y], &row[..vw], e_row, job.terms);
    });
}

fn run_tiles(
    tiles: &mut [TileOut<'_>],
    tile_size: (usize, usize),
    max_energy: usize,
    job: &TileJob<'_>,
) {
    let make = || TileScratch::new(tile_size.0, tile_size.1, job.method, max_energy);
    #[cfg(feature = "parallel")]
    if tiles.len() > 1 && rayon::current_num_threads() > 1 {
        let count = tiles.len();
        let queue = std::sync::Mutex::new(tiles.iter_mut());
        let next = || queue.lock().unwrap_or_else(|e| e.into_inner()).next();
        let drain = || {
            let mut s = make();
            while let Some(tile) = next() {
                process_tile(&mut s, tile, job);
            }
        };
        let helpers = (rayon::current_num_threads() - 1).min(count - 1);
        rayon::in_place_scope(|scope| {
            (0..helpers).for_each(|_| scope.spawn(|_| drain()));
            drain();
        });
        return;
    }
    let mut s = make();
    tiles
        .iter_mut()
        .for_each(|tile| process_tile(&mut s, tile, job));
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
    let ((w, h), (tw, th)) = (
        (image.width() as usize, image.height() as usize),
        (template.width() as usize, template.height() as usize),
    );
    let m_max = mask.as_raw().iter().copied().max().unwrap_or(0);
    if m_max == 0 {
        return zero_scores(positions, rows);
    }
    let (mu1, mu2) = image_moments(image);
    let terms = MaskTerms::new(template, mask, m_max, f64::from(mu1), f64::from(mu2));
    if terms.c_raw == 0.0 && is_ccorr(method) {
        return zero_scores(positions, rows);
    }
    let (tile_w, step_x, nt_x) = axis_tiling(w, tw);
    let (tile_h, step_y, nt_y) = axis_tiling(h, th);
    let inv_max = 1.0 / f32::from(m_max);
    let t_shift = if is_ccorr(method) { 0.0 } else { mu1 };
    let ft = fft::forward(
        tile_w,
        tile_h,
        th,
        weighted_template_rows(template, mask, t_shift, inv_max),
    );
    let fm = (method != Method::Ccorr)
        .then(|| fft::forward(tile_w, tile_h, th, mask_sq_rows(mask, inv_max)));
    let spectra = TemplateSpectra { ft, fm };
    let job = TileJob {
        image,
        template_size: (tw, th),
        spectra: &spectra,
        method,
        fft_scale: 1.0 / (tile_w * tile_h) as f32,
        terms,
    };
    let mut data = vec![0.0f32; positions * rows];
    if nt_x * nt_y == 1 {
        compute_untiled(&job, (tile_w, tile_h), &mut data, positions);
    } else {
        let mut tiles = build_tiles(&mut data, (positions, rows), (step_x, step_y), (nt_x, nt_y));
        run_tiles(&mut tiles, (tile_w, tile_h), step_x * step_y, &job);
    }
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
    #[case((660, 19, 9, 7))]
    #[case((19, 660, 9, 7))]
    #[case((1, 1, 1, 1))]
    fn tiled_and_unit_sizes_match_imageproc(
        #[case] (w, h, tw, th): (u32, u32, u32, u32),
        #[values(
            Method::Sse,
            Method::SseNormalized,
            Method::Ccorr,
            Method::CcorrNormalized
        )]
        method: Method,
    ) {
        let (image, template, mask) = (noise(w, h, 13), noise(tw, th, 71), ellipse_mask(tw, th));
        check_case(&image, &template, &mask, method);
    }

    #[rstest]
    fn tiled_2d_matches_unmasked_match_template(
        #[values(
            Method::Sse,
            Method::SseNormalized,
            Method::Ccorr,
            Method::CcorrNormalized
        )]
        method: Method,
    ) {
        let (image, template) = (noise(660, 660, 19), noise(5, 5, 53));
        let expected = match_template(&image, &template, method).unwrap();
        let actual =
            match_template_with_mask(&image, &template, &all_mask(5, 5, 1), method).unwrap();
        assert_matches_ref(&actual, &expected);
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
