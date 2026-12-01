//! Axis-parameterized ZMAD strip overlap discovery and drift estimation by phase correlation.

use crate::imgproc::phase::phase_correlate;
use image::{GrayImage, Luma, Rgba, RgbaImage};

/// Orientation axis for 2D overlap registration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverlapAxis {
    /// Vertical strip sequence (top image overlapping bottom image).
    Vertical,
    /// Horizontal strip sequence (left image overlapping right image).
    Horizontal,
}

/// Sum of the red, green and blue channels. Registration uses the plain mean of the three
/// channels as brightness, not the BT.601 weighting of [`super::luma::rgb_to_luma_u8`].
fn rgb_sum(p: &Rgba<u8>) -> u32 {
    u32::from(p[0]) + u32::from(p[1]) + u32::from(p[2])
}

/// Integer mean of the colour channels.
fn mean_luma(p: &Rgba<u8>) -> u8 {
    (rgb_sum(p) / 3) as u8
}

/// The pixel of `a` and the pixel of `b` that coincide when `b` overlaps the end of `a` by
/// `overlap`, at depth `depth` into the overlap and position `cross` across it.
fn aligned_pair<'a>(
    a: &'a RgbaImage,
    b: &'a RgbaImage,
    axis: OverlapAxis,
    overlap: u32,
    (depth, cross): (u32, u32),
) -> (&'a Rgba<u8>, &'a Rgba<u8>) {
    match axis {
        OverlapAxis::Vertical => (
            a.get_pixel(cross, a.height() - overlap + depth),
            b.get_pixel(cross, depth),
        ),
        OverlapAxis::Horizontal => (
            a.get_pixel(a.width() - overlap + depth, cross),
            b.get_pixel(depth, cross),
        ),
    }
}

/// Sparse sample grid over a candidate overlap: roughly 15 depths, every third cross position.
fn sample_grid(overlap: u32, cross_dim: u32) -> impl Iterator<Item = (u32, u32)> {
    let depth_step = (overlap / 15).max(1) as usize;
    (0..overlap)
        .step_by(depth_step)
        .flat_map(move |depth| (0..cross_dim).step_by(3).map(move |cross| (depth, cross)))
}

/// Mean absolute difference between the zero-mean brightness of both strips for one candidate
/// overlap. The sample grid is never empty: `overlap` is at least 12 and `cross_dim` at least 1.
fn zmad_score(
    (img_a, img_b): (&RgbaImage, &RgbaImage),
    axis: OverlapAxis,
    overlap: u32,
    cross_dim: u32,
) -> f64 {
    let pairs = || {
        sample_grid(overlap, cross_dim).map(move |at| aligned_pair(img_a, img_b, axis, overlap, at))
    };

    let (sum_a, sum_b, count) = pairs().fold((0u64, 0u64, 0u64), |(sa, sb, n), (pa, pb)| {
        (
            sa + u64::from(rgb_sum(pa) / 3),
            sb + u64::from(rgb_sum(pb) / 3),
            n + 1,
        )
    });

    let (mean_a, mean_b) = (sum_a as f64 / count as f64, sum_b as f64 / count as f64);
    let diff_sum = pairs().fold(0.0f64, |acc, (pa, pb)| {
        let zero_mean_a = f64::from(rgb_sum(pa)) / 3.0 - mean_a;
        let zero_mean_b = f64::from(rgb_sum(pb)) / 3.0 - mean_b;
        acc + (zero_mean_a - zero_mean_b).abs()
    });
    diff_sum / count as f64
}

/// Detects overlap extent between two consecutive image strips using Zero-Mean Absolute Difference (ZMAD).
#[must_use]
pub fn detect_strip_overlap_zmad(
    img_a: &RgbaImage,
    img_b: &RgbaImage,
    axis: OverlapAxis,
    min_ratio: f64,
    max_ratio: f64,
) -> (u32, f64) {
    let (extent_a, extent_b, cross_dim) = match axis {
        OverlapAxis::Vertical => (
            img_a.height(),
            img_b.height(),
            img_a.width().min(img_b.width()),
        ),
        OverlapAxis::Horizontal => (
            img_a.width(),
            img_b.width(),
            img_a.height().min(img_b.height()),
        ),
    };

    let min_overlap = ((extent_a as f64 * min_ratio) as u32).max(12);
    let max_overlap = ((extent_a as f64 * max_ratio) as u32)
        .min(extent_a.saturating_sub(1))
        .min(extent_b.saturating_sub(1));

    if max_overlap <= min_overlap || cross_dim == 0 {
        return (min_overlap, f64::MAX);
    }

    let mut best = (min_overlap, f64::MAX);
    for cand in min_overlap..=max_overlap {
        let score = zmad_score((img_a, img_b), axis, cand, cross_dim);
        if score < best.1 {
            best = (cand, score);
        }
    }
    best
}

/// Brightness of the `w` x `h` window of `img` whose top-left corner is `(x0, y0)`.
fn luma_strip(img: &RgbaImage, (x0, y0): (u32, u32), (w, h): (u32, u32)) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        Luma([mean_luma(img.get_pixel(x0 + x, y0 + y))])
    })
}

/// Smallest correlation response at which the drift estimate is believed. Measured: strips that really overlap give
/// 0.97 to 0.995, unrelated strips about -0.05, and a mis-detected overlap (22 rows instead of 40 under a shadow
/// gradient) 0.71. Below this the strips are not the same picture, so there is no drift to report.
const MIN_RESPONSE: f64 = 0.85;

/// Widest part of the overlap strips, across the stitching axis, that the drift estimate compares.
const MAX_ACROSS: u32 = 512;
/// Deepest part of the overlap strips, along the stitching axis, that the drift estimate compares.
const MAX_ALONG: u32 = 128;

/// Window of both images that the phase-correlation drift estimate compares, and the axis its answer is read
/// along.
struct DriftStrip {
    width: u32,
    height: u32,
    /// Top-left corner of the strip in the first image.
    start_a: (u32, u32),
    /// Top-left corner of the strip in the second image.
    start_b: (u32, u32),
    /// Axis the strips overlap along; the drift is measured across it.
    axis: OverlapAxis,
    /// Largest drift treated as plausible (a quarter of the cross extent).
    max_drift: i64,
}

impl DriftStrip {
    /// The strip covers the overlap along `axis` and the common extent across it. `None` when
    /// that window is empty.
    fn new(img_a: &RgbaImage, img_b: &RgbaImage, axis: OverlapAxis, overlap: u32) -> Option<Self> {
        let strip = match axis {
            OverlapAxis::Vertical => {
                let width = img_a.width().min(img_b.width());
                Self {
                    width,
                    height: overlap,
                    start_a: (0, img_a.height().saturating_sub(overlap)),
                    start_b: (0, 0),
                    axis,
                    max_drift: i64::from(width) / 4,
                }
            }
            OverlapAxis::Horizontal => {
                let height = img_a.height().min(img_b.height());
                Self {
                    width: overlap,
                    height,
                    start_a: (img_a.width().saturating_sub(overlap), 0),
                    start_b: (0, 0),
                    axis,
                    max_drift: i64::from(height) / 4,
                }
            }
        };
        (strip.width > 0 && strip.height > 0).then(|| strip.trimmed())
    }

    /// The central part of the strip that is compared: at most `MAX_ACROSS` across the stitching axis and
    /// `MAX_ALONG` along it. A window of that size holds plenty of texture and keeps the transforms small.
    fn trimmed(mut self) -> Self {
        let (cap_w, cap_h) = match self.axis {
            OverlapAxis::Vertical => (MAX_ACROSS, MAX_ALONG),
            OverlapAxis::Horizontal => (MAX_ALONG, MAX_ACROSS),
        };
        let (w, h) = (self.width.min(cap_w), self.height.min(cap_h));
        let (dx, dy) = ((self.width - w) / 2, (self.height - h) / 2);
        self.start_a = (self.start_a.0 + dx, self.start_a.1 + dy);
        self.start_b = (dx, dy);
        self.width = w;
        self.height = h;
        self
    }
}

/// Measures small orthogonal drift between overlapping slices by phase correlation of the overlap strips.
///
/// The result is the shift, across the stitching axis, to give `img_b` so that its overlap lines up with
/// `img_a`'s: add it to the second picture's offset. A second picture whose content sits 2 px further right
/// (vertical strips) has a drift of -2. Drifts of a quarter of the cross extent or more are not believed and
/// count as no drift, and so do overlaps under 4 px and strips whose correlation peak is weak (they do not show
/// the same picture).
#[must_use]
pub fn estimate_orthogonal_drift_ecc(
    img_a: &RgbaImage,
    img_b: &RgbaImage,
    axis: OverlapAxis,
    overlap_px: u32,
) -> i64 {
    if overlap_px < 4 {
        return 0;
    }
    let Some(strip) = DriftStrip::new(img_a, img_b, axis, overlap_px) else {
        return 0;
    };

    let size = (strip.width, strip.height);
    let strip_a = luma_strip(img_a, strip.start_a, size);
    let strip_b = luma_strip(img_b, strip.start_b, size);
    let confident =
        phase_correlate(&strip_a, &strip_b).filter(|shift| shift.response >= MIN_RESPONSE);
    confident.map_or(0, |shift| {
        let across = match strip.axis {
            OverlapAxis::Vertical => shift.dx,
            OverlapAxis::Horizontal => shift.dy,
        };
        trusted_drift(-across, strip.max_drift)
    })
}

/// Rounds a translation to whole pixels; a drift at or beyond `max_drift` is not believed and
/// counts as no drift.
fn trusted_drift(translation: f64, max_drift: i64) -> i64 {
    let drift = translation.round() as i64;
    if drift.abs() < max_drift { drift } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgproc::testing::noise;
    use rstest::rstest;

    /// Two pictures cut from one textured scene that overlap by `overlap` along `axis`; the second one's content
    /// sits `shift` pixels further along the other axis than the first one's.
    fn shifted_pair(axis: OverlapAxis, overlap: u32, shift: i32) -> (RgbaImage, RgbaImage) {
        sized_pair((90, 60), axis, overlap, shift)
    }

    /// Like [`shifted_pair`] for pictures of `(w, h)` pixels.
    fn sized_pair(
        (w, h): (u32, u32),
        axis: OverlapAxis,
        overlap: u32,
        shift: i32,
    ) -> (RgbaImage, RgbaImage) {
        let scene = noise(w * 2 + 80, h * 2 + 80, 9);
        let cut = |x: i32, y: i32| {
            let part = image::imageops::crop_imm(&scene, x as u32, y as u32, w, h).to_image();
            RgbaImage::from_fn(w, h, |px, py| {
                let v = part.get_pixel(px, py).0[0];
                Rgba([v, v, v, 255])
            })
        };
        match axis {
            OverlapAxis::Vertical => (cut(60, 60), cut(60 - shift, 60 + (h - overlap) as i32)),
            OverlapAxis::Horizontal => (cut(60, 60), cut(60 + (w - overlap) as i32, 60 - shift)),
        }
    }

    #[rstest]
    #[case(OverlapAxis::Vertical, 3, (700, 300), 220)]
    #[case(OverlapAxis::Vertical, -2, (700, 300), 220)]
    #[case(OverlapAxis::Horizontal, 3, (300, 700), 220)]
    #[case(OverlapAxis::Horizontal, -2, (300, 700), 220)]
    fn strips_larger_than_the_window_are_compared_in_their_middle(
        #[case] axis: OverlapAxis,
        #[case] shift: i32,
        #[case] size: (u32, u32),
        #[case] overlap: u32,
    ) {
        let (a, b) = sized_pair(size, axis, overlap, shift);
        assert_eq!(
            estimate_orthogonal_drift_ecc(&a, &b, axis, overlap),
            -i64::from(shift)
        );
    }

    #[rstest]
    #[case(OverlapAxis::Vertical, 1)]
    #[case(OverlapAxis::Vertical, 2)]
    #[case(OverlapAxis::Vertical, 3)]
    #[case(OverlapAxis::Vertical, -3)]
    #[case(OverlapAxis::Vertical, 0)]
    #[case(OverlapAxis::Horizontal, 1)]
    #[case(OverlapAxis::Horizontal, 2)]
    #[case(OverlapAxis::Horizontal, 3)]
    #[case(OverlapAxis::Horizontal, -2)]
    fn a_shifted_strip_reports_the_shift_that_realigns_it(
        #[case] axis: OverlapAxis,
        #[case] shift: i32,
    ) {
        let overlap = 40;
        let (a, b) = shifted_pair(axis, overlap, shift);
        assert_eq!(
            estimate_orthogonal_drift_ecc(&a, &b, axis, overlap),
            -i64::from(shift)
        );
    }

    #[rstest]
    #[case::sub_pixel_is_none(0.4, 10, 0)]
    #[case::small_positive(3.4, 10, 3)]
    #[case::small_negative_rounds_away(-3.6, 10, -4)]
    #[case::at_the_limit_is_rejected(10.0, 10, 0)]
    #[case::beyond_the_limit_is_rejected(-12.0, 10, 0)]
    fn drift_is_trusted_only_below_the_limit(
        #[case] translation: f64,
        #[case] max_drift: i64,
        #[case] want: i64,
    ) {
        assert_eq!(trusted_drift(translation, max_drift), want);
    }

    /// Reported by docula: under a shadow gradient and a brightness change the overlap search finds 22 rows
    /// instead of 40, and the strips of that wrong overlap used to give a drift of -1.
    #[test]
    fn strips_that_do_not_show_the_same_picture_have_no_drift() {
        let page = |x: u32, y: u32| -> f32 {
            let textured = y % 18 < 6 && x > 10 && x < 110;
            if textured {
                (((x * 17 + y * 31) % 180) + 30) as f32
            } else {
                255.0
            }
        };
        let grey = |v: f32| {
            let level = v.clamp(0.0, 255.0) as u8;
            Rgba([level, level, level, 255])
        };
        let top = RgbaImage::from_fn(120, 140, |x, y| grey(page(x, y) - y as f32 / 140.0 * 60.0));
        let bottom = RgbaImage::from_fn(120, 140, |x, y| grey(page(x, y + 100) + 20.0));
        let (found, _) =
            detect_strip_overlap_zmad(&top, &bottom, OverlapAxis::Vertical, 0.05, 0.75);
        assert_eq!(
            estimate_orthogonal_drift_ecc(&top, &bottom, OverlapAxis::Vertical, found),
            0
        );
        assert_eq!(
            estimate_orthogonal_drift_ecc(&top, &bottom, OverlapAxis::Vertical, 40),
            0
        );
    }
}
