//! The rotated BRIEF descriptor: 256 comparisons of pattern points turned by the angle of the keypoint.

use super::super::features::Descriptor;
use super::level::{Level, Pyramid};
use super::math::mul_add;
use super::pattern::BIT_PATTERN_31;
use super::smooth::blur;
use super::{KeyPoint, OrbParams, random};
use image::GrayImage;

/// The 512 points of the pattern for `patch_size`.
fn pattern(patch_size: u32) -> Vec<(f32, f32)> {
    let points: Vec<(i32, i32)> = if patch_size == 31 {
        BIT_PATTERN_31
            .iter()
            .map(|&(x, y)| (i32::from(x), i32::from(y)))
            .collect()
    } else {
        random::pattern(patch_size, 512)
    };
    points.iter().map(|&(x, y)| (x as f32, y as f32)).collect()
}

/// The offsets of the pattern points for a keypoint turned by `angle` degrees.
pub(super) fn turned(pattern: &[(f32, f32)], angle: f32) -> impl Iterator<Item = (isize, isize)> {
    let radians = angle * (std::f64::consts::PI / 180.0) as f32;
    let (cos, sin) = (radians.cos(), radians.sin());
    pattern.iter().map(move |&(px, py)| {
        let x = mul_add(px, cos, -(py * sin));
        let y = mul_add(px, sin, py * cos);
        (x.round_ties_even() as isize, y.round_ties_even() as isize)
    })
}

/// The smoothed pixel at `(x, y)` of a level: the blurred level inside it, and outside it the mirrored level,
/// which OpenCV leaves unblurred.
fn sample(level: &Level<'_>, smooth: &GrayImage, x: isize, y: isize) -> u8 {
    let (w, h) = (smooth.width() as isize, smooth.height() as isize);
    if (0..w).contains(&x) && (0..h).contains(&y) {
        smooth.as_raw()[(y * w + x) as usize]
    } else {
        level.mirrored(x, y)
    }
}

fn descriptor(
    level: &Level<'_>,
    smooth: &GrayImage,
    pattern: &[(f32, f32)],
    k: &KeyPoint,
) -> Descriptor {
    let inverse = 1.0f32 / level.scale;
    let centre = |v: f32| (v * inverse).round_ties_even() as isize;
    let (x, y) = (centre(k.x), centre(k.y));
    let mut points = turned(pattern, k.angle)
        .map(|(dx, dy)| sample(level, smooth, x.saturating_add(dx), y.saturating_add(dy)));
    let mut words = [0u64; 4];
    for bit in 0..256 {
        let (first, second) = (points.next(), points.next());
        words[bit / 64] |= u64::from(first < second) << (bit % 64);
    }
    words
}

/// The descriptors of `keypoints`, each sampled on the level of its octave.
pub(super) fn describe(
    pyramid: &Pyramid<'_>,
    keypoints: &[KeyPoint],
    params: &OrbParams,
) -> Vec<Descriptor> {
    let pattern = pattern(params.patch_size);
    let mut smooth: Vec<Option<GrayImage>> = pyramid.levels.iter().map(|_| None).collect();
    keypoints
        .iter()
        .map(|k| {
            let octave = k.octave as usize;
            let level = &pyramid.levels[octave];
            if level.image.is_empty() {
                return Descriptor::default();
            }
            let smooth = smooth[octave].get_or_insert_with(|| blur(&level.image));
            descriptor(level, smooth, &pattern, k)
        })
        .collect()
}
