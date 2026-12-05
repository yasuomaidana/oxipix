//! Panorama stitching of overlapping frames: FAST corners with BRIEF descriptors, mutual nearest-neighbour
//! matching, a RANSAC homography between each frame and the one before it, and a feathered blend on a canvas
//! that holds every warped frame.

use super::error::MosaicError;
use image::{GrayImage, Luma, RgbaImage};
use oxipix_core::luma::rgba_to_luma_vec;
use oxipix_imgproc::features::{
    Descriptor, MARGIN, Pair, brief, fast9, match_nearest, strongest, suppress_non_max,
};
use oxipix_imgproc::warp::{solve8, warp_perspective};

/// A row-major 3x3 matrix.
type Mat3 = [f64; 9];
/// A matched point pair: position in the later frame and in the earlier one.
type Match = ((f64, f64), (f64, f64));

/// Reprojection error in pixels under which a match supports a homography.
const INLIER_PIXELS: f64 = 3.0;
/// Fewest supporting matches for a pair of frames to count as overlapping.
const MIN_INLIERS: usize = 8;
/// Hamming distance (of 256 bits) above which two descriptors do not match.
const MAX_DISTANCE: u32 = 64;
/// Corners kept per frame.
const MAX_CORNERS: usize = 500;
/// RANSAC rounds.
const ROUNDS: usize = 600;

/// Keypoints of one frame with their descriptors.
struct Features {
    points: Vec<(u32, u32)>,
    descriptors: Vec<Descriptor>,
}

/// Deterministic pseudo-random numbers (an LCG), so stitching is repeatable.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % below
    }
}

/// The 256 point pairs of the BRIEF test pattern, inside the 31x31 patch.
fn test_pattern() -> Vec<Pair> {
    let mut random = Lcg(0x5eed);
    (0..256)
        .map(|_| (0..4).map(|_| random.next(31) as u32).collect::<Vec<_>>())
        .map(|p| (p[0], p[1], p[2], p[3]))
        .collect()
}

fn features(gray: &GrayImage, pattern: &[Pair]) -> Features {
    let corners = suppress_non_max(&fast9(gray, 20), gray.width(), gray.height());
    let points: Vec<(u32, u32)> = strongest(corners, MAX_CORNERS * 4)
        .into_iter()
        .filter(|c| {
            (MARGIN..gray.width().saturating_sub(MARGIN)).contains(&c.x)
                && (MARGIN..gray.height().saturating_sub(MARGIN)).contains(&c.y)
        })
        .take(MAX_CORNERS)
        .map(|c| (c.x, c.y))
        .collect();
    let descriptors = brief(gray, &points, pattern);
    Features {
        points,
        descriptors,
    }
}

/// Matches that are each other's nearest neighbour, as `(later frame, earlier frame)` positions.
fn mutual_matches(earlier: &Features, later: &Features) -> Vec<Match> {
    let forward = match_nearest(&later.descriptors, &earlier.descriptors, MAX_DISTANCE);
    let backward = match_nearest(&earlier.descriptors, &later.descriptors, MAX_DISTANCE);
    let at = |(x, y): (u32, u32)| (f64::from(x), f64::from(y));
    forward
        .into_iter()
        .filter(|(l, e, _)| backward.iter().any(|(be, bl, _)| be == e && bl == l))
        .map(|(l, e, _)| (at(later.points[l]), at(earlier.points[e])))
        .collect()
}

fn multiply(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|i| (0..3).map(|k| a[i / 3 * 3 + k] * b[k * 3 + i % 3]).sum())
}

fn invert(m: &Mat3) -> Option<Mat3> {
    let cofactor = |r: usize, c: usize| {
        let at = |i: usize, j: usize| m[((r + i) % 3) * 3 + (c + j) % 3];
        at(1, 1) * at(2, 2) - at(1, 2) * at(2, 1)
    };
    let det = m[0] * cofactor(0, 0) + m[1] * cofactor(0, 1) + m[2] * cofactor(0, 2);
    (det.abs() > 1e-12).then(|| std::array::from_fn(|i| cofactor(i % 3, i / 3) / det))
}

fn apply(m: &Mat3, (x, y): (f64, f64)) -> (f64, f64) {
    let [u, v, w]: [f64; 3] =
        std::array::from_fn(|r| m[r * 3] * x + m[r * 3 + 1] * y + m[r * 3 + 2]);
    (u / w, v / w)
}

/// Similarity that moves the points' centroid to the origin and their mean distance to the centre to sqrt(2).
fn normalisation(points: impl Iterator<Item = (f64, f64)> + Clone) -> Mat3 {
    let n = points.clone().count() as f64;
    let (cx, cy) = points
        .clone()
        .fold((0.0, 0.0), |s, p| (s.0 + p.0 / n, s.1 + p.1 / n));
    let mean = points.map(|p| (p.0 - cx).hypot(p.1 - cy)).sum::<f64>() / n;
    let s = if mean > 1e-12 {
        std::f64::consts::SQRT_2 / mean
    } else {
        1.0
    };
    [s, 0.0, -s * cx, 0.0, s, -s * cy, 0.0, 0.0, 1.0]
}

/// Least-squares homography taking each match's first point to its second, from at least four matches.
fn fit(matches: &[Match]) -> Option<Mat3> {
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

fn inliers(model: &Mat3, matches: &[Match]) -> Vec<Match> {
    matches
        .iter()
        .copied()
        .filter(|(from, to)| {
            let (x, y) = apply(model, *from);
            (x - to.0).hypot(y - to.1) < INLIER_PIXELS
        })
        .collect()
}

/// RANSAC over four-match samples, then a refit on the winning inliers.
fn robust_homography(matches: &[Match]) -> Option<Mat3> {
    if matches.len() < MIN_INLIERS {
        return None;
    }
    let mut random = Lcg(0xc0ffee);
    let mut best: Vec<Match> = Vec::new();
    for _ in 0..ROUNDS {
        let sample: Vec<Match> = (0..4)
            .map(|_| matches[random.next(matches.len())])
            .collect();
        let Some(model) = fit(&sample) else { continue };
        let supporters = inliers(&model, matches);
        if supporters.len() > best.len() {
            best = supporters;
        }
    }
    let refined = fit(&best)?;
    let supporters = inliers(&refined, matches);
    (supporters.len() >= MIN_INLIERS).then_some(refined)
}

/// Weight of a frame pixel: 1 from `blend` pixels inside its edges, falling to nearly 0 at the edge.
fn edge_weights(w: u32, h: u32) -> GrayImage {
    let blend = (w.min(h) / 8).max(1);
    GrayImage::from_fn(w, h, |x, y| {
        let edge = (x + 1).min(w - x).min(y + 1).min(h - y).min(blend);
        Luma([(edge * 255 / blend) as u8])
    })
}

/// Canvas holding every frame under the maps `to_first`: its top-left corner and size.
fn canvas(sizes: &[(u32, u32)], to_first: &[Mat3]) -> Result<(i64, i64, u32, u32), MosaicError> {
    let bad = || {
        MosaicError::RegistrationError("The frames do not form a plausible panorama".to_string())
    };
    let mut bounds = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for ((w, h), m) in sizes.iter().zip(to_first) {
        let (right, bottom) = (
            f64::from(w.saturating_sub(1)),
            f64::from(h.saturating_sub(1)),
        );
        for corner in [(0.0, 0.0), (right, 0.0), (right, bottom), (0.0, bottom)] {
            let (x, y) = apply(m, corner);
            if !(x.is_finite() && y.is_finite()) {
                return Err(bad());
            }
            bounds = (
                bounds.0.min(x),
                bounds.1.min(y),
                bounds.2.max(x),
                bounds.3.max(y),
            );
        }
    }
    // Rounding noise of a few 1e-14 must not move the canvas by a whole pixel.
    let (left, top) = ((bounds.0 + 1e-6).floor(), (bounds.1 + 1e-6).floor());
    let (w, h) = (
        (bounds.2 - 1e-6).ceil() - left + 1.0,
        (bounds.3 - 1e-6).ceil() - top + 1.0,
    );
    let frames: f64 = sizes
        .iter()
        .map(|(w, h)| f64::from(*w) * f64::from(*h))
        .sum();
    if w * h > 4.0 * frames {
        return Err(bad());
    }
    Ok((left as i64, top as i64, w as u32, h as u32))
}

/// Adds every frame warped onto the canvas to running sums and normalises. Uncovered pixels are white.
fn blend(
    frames: &[&RgbaImage],
    to_canvas: &[Mat3],
    (cw, ch): (u32, u32),
) -> Result<RgbaImage, MosaicError> {
    let pixels = cw as usize * ch as usize;
    let (mut colour, mut weight) = (vec![0f32; pixels * 3], vec![0f32; pixels]);
    for (frame, map) in frames.iter().zip(to_canvas) {
        let inverse = invert(map)
            .ok_or_else(|| MosaicError::RegistrationError("A frame map is singular".to_string()))?;
        let m: [f32; 9] = inverse.map(|v| v as f32);
        let warped = warp_perspective(*frame, &m, (cw, ch));
        let weights = warp_perspective(&edge_weights(frame.width(), frame.height()), &m, (cw, ch));
        for (i, (px, wv)) in warped
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(weights.iter())
            .enumerate()
        {
            let w = f32::from(*wv) / 255.0;
            weight[i] += w;
            colour[i * 3..][..3]
                .iter_mut()
                .zip(px)
                .for_each(|(c, v)| *c += w * f32::from(*v));
        }
    }
    let mut out = vec![255u8; pixels * 4];
    for ((px, c), w) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(colour.as_chunks::<3>().0)
        .zip(&weight)
    {
        if *w > 0.0 {
            px[..3]
                .iter_mut()
                .zip(c)
                .for_each(|(o, v)| *o = (v / w + 0.5) as u8);
        }
    }
    Ok(RgbaImage::from_raw(cw, ch, out).expect("four bytes per canvas pixel"))
}

/// Stitches overlapping frames, given in order with each overlapping the one before, into one picture.
///
/// Corners ([`fast9`]) are matched between consecutive frames with BRIEF descriptors, a RANSAC homography maps
/// each frame onto the previous one, and the warped frames are blended with weights that fall towards their
/// edges (see [`super::stitch_frames_feathered`] for pure translations). The first frame keeps its pixels and
/// the others are warped into its plane; uncovered canvas is white and the result is opaque. One frame is
/// returned as it is.
///
/// Fails when there are no frames, when two consecutive frames share too few features (they need texture and
/// at least 35 pixels on each side), or when the maps do not give a plausible canvas.
pub fn stitch_panorama(frames: &[&RgbaImage]) -> Result<RgbaImage, MosaicError> {
    let Some(first) = frames.first() else {
        return Err(MosaicError::InvalidDimensions {
            width: 0,
            height: 0,
            reason: "No frames provided for panorama stitching".to_string(),
        });
    };
    if frames.len() == 1 {
        return Ok((*first).clone());
    }
    let pattern = test_pattern();
    let all: Vec<Features> = frames
        .iter()
        .map(|f| {
            let gray = GrayImage::from_raw(f.width(), f.height(), rgba_to_luma_vec(f))
                .expect("one luma value per pixel");
            features(&gray, &pattern)
        })
        .collect();
    let mut to_first: Vec<Mat3> = vec![[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]];
    for (k, pair) in all.windows(2).enumerate() {
        let step = robust_homography(&mutual_matches(&pair[0], &pair[1])).ok_or_else(|| {
            MosaicError::RegistrationError(format!(
                "Frames {k} and {} share too few features",
                k + 1
            ))
        })?;
        to_first.push(multiply(&to_first[k], &step));
    }
    let sizes: Vec<(u32, u32)> = frames.iter().map(|f| f.dimensions()).collect();
    let (left, top, cw, ch) = canvas(&sizes, &to_first)?;
    let shift = [1.0, 0.0, -left as f64, 0.0, 1.0, -top as f64, 0.0, 0.0, 1.0];
    let to_canvas: Vec<Mat3> = to_first.iter().map(|m| multiply(&shift, m)).collect();
    blend(frames, &to_canvas, (cw, ch))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, imageops::crop_imm};
    use oxipix_core::testing::noise;

    fn rgba(gray: &GrayImage) -> RgbaImage {
        RgbaImage::from_fn(gray.width(), gray.height(), |x, y| {
            let v = gray.get_pixel(x, y).0[0];
            Rgba([v, v, v, 255])
        })
    }

    /// Frames cut from one textured scene at the given left edges.
    fn scene_frames(lefts: &[u32], (w, h): (u32, u32)) -> (GrayImage, Vec<RgbaImage>) {
        let scene = noise(lefts.iter().max().unwrap() + w, h, 21);
        let frames = lefts
            .iter()
            .map(|x| rgba(&crop_imm(&scene, *x, 0, w, h).to_image()))
            .collect();
        (scene, frames)
    }

    #[test]
    fn overlapping_frames_are_stitched_into_the_scene() {
        let (scene, frames) = scene_frames(&[0, 110, 220], (160, 120));
        let refs: Vec<&RgbaImage> = frames.iter().collect();
        let out = stitch_panorama(&refs).unwrap();
        assert!(
            out.width().abs_diff(380) <= 2 && out.height().abs_diff(120) <= 2,
            "{:?}",
            out.dimensions()
        );
        let (mut sum, mut count) = (0u64, 0u64);
        for y in 4..116 {
            for x in 4..376 {
                let got = u64::from(out.get_pixel(x, y)[0]);
                sum += got.abs_diff(u64::from(scene.get_pixel(x, y).0[0]));
                count += 1;
            }
        }
        assert!(sum / count < 6, "mean error {}", sum / count);
    }

    #[test]
    fn canvas_not_reached_by_any_frame_stays_white() {
        let scene = noise(330, 190, 21);
        let a = rgba(&crop_imm(&scene, 0, 0, 160, 120).to_image());
        let b = rgba(&crop_imm(&scene, 110, 60, 160, 120).to_image());
        let out = stitch_panorama(&[&a, &b]).unwrap();
        assert_eq!(out.dimensions(), (270, 180));
        assert_eq!(out.get_pixel(269, 2), &image::Rgba([255, 255, 255, 255]));
        assert_eq!(out.get_pixel(2, 177), &image::Rgba([255, 255, 255, 255]));
    }

    #[test]
    fn one_frame_is_returned_and_no_frames_is_an_error() {
        let (_, frames) = scene_frames(&[0], (50, 50));
        assert_eq!(stitch_panorama(&[&frames[0]]).unwrap(), frames[0]);
        assert!(matches!(
            stitch_panorama(&[]),
            Err(MosaicError::InvalidDimensions { .. })
        ));
    }

    #[test]
    fn unrelated_or_tiny_frames_do_not_stitch() {
        let (a, b) = (rgba(&noise(120, 90, 1)), rgba(&noise(120, 90, 2)));
        let err = stitch_panorama(&[&a, &b]).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Registration or homography error: Frames 0 and 1 share too few features"
        );
        let tiny = RgbaImage::new(20, 20);
        assert!(stitch_panorama(&[&tiny, &tiny]).is_err());
    }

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
        assert!(inliers(&model, &matches).len() == 4);
        let collinear: Vec<Match> = (0..4)
            .map(|i| ((f64::from(i), 0.0), (f64::from(i), 0.0)))
            .collect();
        assert!(fit(&collinear).is_none());
        assert!(robust_homography(&matches).is_none());
        let same = [Match::default(); 12];
        assert!(robust_homography(&same).is_none());
    }

    #[test]
    fn implausible_canvases_are_rejected() {
        let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let far = [1.0, 0.0, 1.0e6, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        assert!(canvas(&[(10, 10), (10, 10)], &[id, far]).is_err());
        let vanishing = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        assert!(canvas(&[(10, 10)], &[vanishing]).is_err());
        let a = RgbaImage::new(4, 4);
        assert!(blend(&[&a], &[[0.0; 9]], (4, 4)).is_err());
    }
}
