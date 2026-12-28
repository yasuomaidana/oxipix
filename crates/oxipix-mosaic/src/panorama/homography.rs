//! 3x3 maps between the pixels of two frames.

use oxipix_imgproc::warp::solve8;

/// A row-major 3x3 matrix.
pub(super) type Mat3 = [f64; 9];
/// A matched point pair: position in the later frame and in the earlier one.
pub(super) type Match = ((f64, f64), (f64, f64));

/// Errors of matched positions below this many pixels are not worth a more complex map.
const PRECISION: f64 = 0.1;

pub(super) const IDENTITY: Mat3 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];

pub(super) fn multiply(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|i| (0..3).map(|k| a[i / 3 * 3 + k] * b[k * 3 + i % 3]).sum())
}

pub(super) fn invert(m: &Mat3) -> Option<Mat3> {
    let cofactor = |r: usize, c: usize| {
        let at = |i: usize, j: usize| m[((r + i) % 3) * 3 + (c + j) % 3];
        at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1)
    };
    let det = m[0] * cofactor(0, 0) + m[1] * cofactor(0, 1) + m[2] * cofactor(0, 2);
    (det.abs() > 1e-12).then(|| std::array::from_fn(|i| cofactor(i % 3, i / 3) / det))
}

pub(super) fn apply(m: &Mat3, (x, y): (f64, f64)) -> (f64, f64) {
    let [u, v, w]: [f64; 3] =
        std::array::from_fn(|r| m[r * 3] * x + m[r * 3 + 1] * y + m[r * 3 + 2]);
    (u / w, v / w)
}

fn centre(points: impl ExactSizeIterator<Item = (f64, f64)>) -> (f64, f64) {
    let n = points.len() as f64;
    points.fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n))
}

/// Similarity that moves the points' centroid to the origin and their mean distance to the centre to sqrt(2).
fn normalisation(points: impl ExactSizeIterator<Item = (f64, f64)> + Clone) -> Mat3 {
    let n = points.len() as f64;
    let (cx, cy) = centre(points.clone());
    let mean = points.map(|p| (p.0 - cx).hypot(p.1 - cy)).sum::<f64>() / n;
    let s = if mean > 1e-12 {
        std::f64::consts::SQRT_2 / mean
    } else {
        1.0
    };
    [s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0]
}

/// The middles of the corner pixels of a picture of size `(w, h)`, clockwise from the top left.
pub(super) fn corners((w, h): (u32, u32)) -> [(f64, f64); 4] {
    let (right, bottom) = (
        f64::from(w.saturating_sub(1)),
        f64::from(h.saturating_sub(1)),
    );
    [(0.0, 0.0), (right, 0.0), (right, bottom), (0.0, bottom)]
}

/// Whether the horizon of the map crosses a frame of this size: its corners would then not bound its image.
pub(super) fn folds(m: &Mat3, size: (u32, u32)) -> bool {
    let depths = corners(size).map(|(x, y)| m[6] * x + m[7] * y + m[8]);
    depths.iter().any(|d| d * depths[0] <= 0.0)
}

/// Most that a frame may be stretched or shrunk at a corner.
const STRETCH: f64 = 2.5;

/// Whether a camera held over a flat page could have made this map of a frame of size `(w, h)`: it neither mirrors
/// the frame, nor folds it over the horizon, nor stretches any corner too much.
pub(super) fn plausible(m: &Mat3, size: (u32, u32)) -> bool {
    let det = m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6]);
    corners(size)
        .iter()
        .map(|(x, y)| det / (m[6] * x + m[7] * y + m[8]).powi(3))
        .all(|area| (STRETCH.powi(-2)..STRETCH.powi(2)).contains(&area))
}

/// Least-squares turn, scale and shift taking each match's first point to its second. `None` when all first points
/// are the same.
pub(super) fn similarity(matches: &[Match]) -> Option<Mat3> {
    let from = centre(matches.iter().map(|m| m.0));
    let to = centre(matches.iter().map(|m| m.1));
    let (mut along, mut across, mut square) = (0.0, 0.0, 0.0);
    for (p, q) in matches {
        let (px, py) = (p.0 - from.0, p.1 - from.1);
        let (qx, qy) = (q.0 - to.0, q.1 - to.1);
        along += px * qx + py * qy;
        across += px * qy - py * qx;
        square += px * px + py * py;
    }
    (square > 0.0).then(|| {
        let (c, s) = (along / square, across / square);
        let shift = (
            to.0 - c * from.0 + s * from.1,
            to.1 - s * from.0 - c * from.1,
        );
        [c, -s, shift.0, s, c, shift.1, 0.0, 0.0, 1.0]
    })
}

/// Least-squares homography taking each match's first point to its second, from at least four matches.
pub(super) fn fit(matches: &[Match]) -> Option<Mat3> {
    let (ts, td) = (
        normalisation(matches.iter().map(|m| m.0)),
        normalisation(matches.iter().map(|m| m.1)),
    );
    let mut normal = [[0.0f64; 9]; 8];
    for (from, to) in matches {
        let ((x, y), (u, v)) = (apply(&ts, *from), apply(&td, *to));
        let rows = [
            [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u],
            [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v],
        ];
        for row in rows {
            for i in 0..8 {
                (0..9).for_each(|j| normal[i][j] += row[i] * row[j]);
            }
        }
    }
    let h = solve8(normal)?;
    let normalised = [h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7], 1.0];
    Some(multiply(&multiply(&invert(&td)?, &normalised), &ts))
}

/// How far, in pixels, the worst of `corners` moves when a homography is fitted to matches at `points` and each of
/// their coordinates has an independent error of one pixel. Points along a line, or in a small part of a frame, leave
/// its far side loose. `None` when they do not determine a homography at all.
///
/// The slopes are those of the identity, which a map between two views of one page resembles closely enough.
pub(super) fn looseness(points: &[(f64, f64)], corners: &[(f64, f64)]) -> Option<f64> {
    let normalise = normalisation(points.iter().copied());
    // How the two coordinates of an image change with each of the eight parameters.
    let slopes = |p: &(f64, f64)| {
        let (x, y) = apply(&normalise, *p);
        [
            [x, y, 1.0, 0.0, 0.0, 0.0, -x * x, -x * y],
            [0.0, 0.0, 0.0, x, y, 1.0, -x * y, -y * y],
        ]
    };
    let mut normal = [[0.0f64; 9]; 8];
    for row in points.iter().flat_map(slopes) {
        for (sums, own) in normal.iter_mut().zip(row) {
            sums.iter_mut().zip(row).for_each(|(s, v)| *s += own * v);
        }
    }
    let variance = |slope: [f64; 8]| {
        let mut system = normal;
        for (equation, s) in system.iter_mut().zip(slope) {
            equation[8] = s;
        }
        let solved = solve8(system)?;
        Some(solved.iter().zip(slope).map(|(a, b)| a * b).sum::<f64>())
    };
    corners.iter().try_fold(0.0, |worst: f64, corner| {
        let [across, down] = slopes(corner).map(variance);
        Some(worst.max((across? + down?).sqrt()))
    })
}

/// The matches that `model` maps to within `tolerance` pixels of their partner.
pub(super) fn inliers(model: &Mat3, matches: &[Match], tolerance: f64) -> Vec<Match> {
    matches
        .iter()
        .copied()
        .filter(|(from, to)| distance(apply(model, *from), *to) < tolerance)
        .collect()
}

pub(super) fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).hypot(a.1 - b.1)
}

/// The similarity, or the homography when it explains `matches` so much better that its four further parameters are
/// not just fitted to noise (Bayesian information criterion). Noise in them is what bends a frame far away from the
/// strip that it shares.
fn simplest(matches: &[Match]) -> Option<Mat3> {
    let n = 2.0 * matches.len() as f64;
    let score = |map: &Mat3, parameters: f64| {
        let squares: f64 = matches
            .iter()
            .map(|(from, to)| distance(apply(map, *from), *to).powi(2))
            .sum();
        n * (squares / n + PRECISION * PRECISION).ln() + parameters * n.ln()
    };
    let simple = similarity(matches)?;
    let full = fit(matches).filter(|full| score(full, 8.0) < score(&simple, 4.0));
    Some(full.unwrap_or(simple))
}

/// Fits `matches` again and again, each time to those within the next of `tolerances` of the last model.
/// `None` when fewer than `least` remain.
pub(super) fn tighten(
    start: Mat3,
    matches: &[Match],
    tolerances: &[f64],
    least: usize,
) -> Option<Mat3> {
    tolerances.iter().try_fold(start, |model, tolerance| {
        let near = inliers(&model, matches, *tolerance);
        if near.len() < least {
            None
        } else {
            simplest(&near)
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_helpers_and_fitting() {
        let m = [2.0, 0.0, 3.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0];
        let inv = invert(&m).unwrap();
        let back = apply(&inv, apply(&m, (5.0, 7.0)));
        assert!((back.0 - 5.0).abs() < 1e-9 && (back.1 - 7.0).abs() < 1e-9);
        assert!(invert(&[0.0; 9]).is_none());
        let square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)];
        let matches: Vec<Match> = square.iter().map(|p| (*p, apply(&m, *p))).collect();
        let model = fit(&matches).unwrap();
        assert!(inliers(&model, &matches, 3.0).len() == 4);
        let collinear: Vec<Match> = (0..4)
            .map(|i| ((f64::from(i), 0.0), (f64::from(i), 0.0)))
            .collect();
        assert!(fit(&collinear).is_none());
        assert!(tighten(IDENTITY, &matches, &[f64::MAX], 4).is_some());
        assert!(tighten(IDENTITY, &matches, &[f64::MAX, 3.0], 5).is_none());
        assert!(fit(&[Match::default(); 12]).is_none());
    }

    /// Perspective `g` on both axes of an 800x600 frame. Corners of invoices stretch 2.5 times at about 0.15.
    #[rstest::rstest]
    #[case::flat([1.0, 0.0, 9.0, 0.0, 1.0, 5.0, 0.0, 0.0, 1.0], true)]
    #[case::the_same_with_all_signs_turned([-1.0, 0.0, -9.0, 0.0, -1.0, -5.0, 0.0, 0.0, -1.0], true)]
    #[case::a_little_askew([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1e-4, 1e-4, 1.0], true)]
    #[case::steep([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 9e-4, 9e-4, 1.0], false)]
    #[case::over_the_horizon([1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -2e-3, 0.0, 1.0], false)]
    #[case::mirrored([-1.0, 0.0, 800.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], false)]
    #[case::much_larger([3.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0], false)]
    fn only_maps_that_a_camera_can_make_are_plausible(#[case] map: Mat3, #[case] expected: bool) {
        assert_eq!(plausible(&map, (800, 600)), expected);
    }

    #[test]
    fn matches_along_a_line_leave_the_far_corners_loose() {
        let strip = |rows: u32| -> Vec<(f64, f64)> {
            let at = |i: u32| (f64::from(i % 50) * 16.0, f64::from(i / 50) * 8.0);
            (0..50 * rows).map(at).collect()
        };
        let far = corners((800, 1000));
        let loose = |rows| looseness(&strip(rows), &far);
        assert_eq!(loose(1), None);
        let (thin, thick) = (loose(4).unwrap(), loose(25).unwrap());
        assert!(thin > 20.0 && thick < 3.0, "{thin} {thick}");
    }
}
