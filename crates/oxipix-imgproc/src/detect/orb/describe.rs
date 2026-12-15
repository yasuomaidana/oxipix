//! The rotated BRIEF descriptor: 256 comparisons of pattern points turned by the angle of the keypoint.

use super::super::features::Descriptor;
use super::level::{Level, Pyramid};
use super::math::mul_add;
use super::pattern::BIT_PATTERN_31;
use super::smooth::Blurrer;
use super::{KeyPoint, OrbParams, random};
use std::ops::Range;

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

/// A blurred rectangle of a level: the columns `xs` and rows `ys` of it, row by row.
struct Window<'a> {
    pixels: &'a [u8],
    xs: Range<usize>,
    ys: Range<usize>,
}

/// The smoothed pixel at `(x, y)` of a level: the blurred level inside it, and outside it the mirrored level,
/// which OpenCV leaves unblurred. A point inside the level is always inside the window.
fn sample(level: &Level<'_>, window: &Window<'_>, x: isize, y: isize) -> u8 {
    let (w, h) = level.image.dimensions();
    if (0..w as isize).contains(&x) && (0..h as isize).contains(&y) {
        let (column, row) = (x as usize - window.xs.start, y as usize - window.ys.start);
        window.pixels[row * window.xs.len() + column]
    } else {
        level.mirrored(x, y)
    }
}

/// The pixel of the level under the keypoint.
fn centre(level: &Level<'_>, k: &KeyPoint) -> (isize, isize) {
    let inverse = 1.0f32 / level.scale;
    let at = |v: f32| (v * inverse).round_ties_even() as isize;
    (at(k.x), at(k.y))
}

/// The part of `0..length` within `radius` of `middle`.
fn around(middle: isize, radius: usize, length: u32) -> Range<usize> {
    let clamp = |v: isize| v.clamp(0, length as isize) as usize;
    let radius = radius as isize;
    clamp(middle.saturating_sub(radius))..clamp(middle.saturating_add(radius + 1))
}

fn descriptor(
    level: &Level<'_>,
    window: &Window<'_>,
    pattern: &[(f32, f32)],
    k: &KeyPoint,
) -> Descriptor {
    let (x, y) = centre(level, k);
    let points = turned(pattern, k.angle);
    match inside(window, x, y, reach(pattern)) {
        // Every point is in the window, whatever the angle: no point needs looking at on its own.
        Some(middle) => {
            let stride = window.xs.len() as isize;
            compare(points.map(|(dx, dy)| window.pixels[(middle + dy * stride + dx) as usize]))
        }
        None => compare(
            points
                .map(|(dx, dy)| sample(level, window, x.saturating_add(dx), y.saturating_add(dy))),
        ),
    }
}

/// The index of `(x, y)` in the window, when the window holds everything within `radius` of it.
fn inside(window: &Window<'_>, x: isize, y: isize, radius: usize) -> Option<isize> {
    let radius = radius as isize;
    let holds = |range: &Range<usize>, v: isize| {
        v >= range.start as isize + radius && v < range.end as isize - radius
    };
    (holds(&window.xs, x) && holds(&window.ys, y)).then(|| {
        (y - window.ys.start as isize) * window.xs.len() as isize + x - window.xs.start as isize
    })
}

/// Bit `i` is whether the first pixel of pair `i` is darker than the second.
fn compare(mut points: impl Iterator<Item = u8>) -> Descriptor {
    std::array::from_fn(|_| {
        (0..64).fold(0u64, |word, bit| {
            let (first, second) = (points.next(), points.next());
            word | u64::from(first < second) << bit
        })
    })
}

/// How far from its keypoint any turned point of the pattern can be.
fn reach(pattern: &[(f32, f32)]) -> usize {
    let far = pattern.iter().map(|p| p.0.hypot(p.1)).fold(0.0, f32::max);
    far.ceil() as usize + 1
}

/// Whether blurring the whole level costs less than blurring around each of its `count` keypoints.
fn dense(level: &Level<'_>, count: usize, radius: usize) -> bool {
    let (w, h) = level.image.dimensions();
    let patch = (2 * radius + 1).saturating_pow(2);
    count.saturating_mul(patch) >= w as usize * h as usize
}

/// The descriptors of the keypoints of one level.
struct Describer<'a> {
    level: &'a Level<'a>,
    pattern: &'a [(f32, f32)],
    radius: usize,
    blurrer: Blurrer,
    /// The whole level blurred, when that is the cheaper way.
    whole: Option<Vec<u8>>,
}

impl<'a> Describer<'a> {
    fn new(level: &'a Level<'a>, pattern: &'a [(f32, f32)], count: usize) -> Self {
        let radius = reach(pattern);
        let mut blurrer = Blurrer::new();
        let (w, h) = level.image.dimensions();
        let whole = dense(level, count, radius).then(|| {
            blurrer
                .patch(&level.image, 0..w as usize, 0..h as usize)
                .to_vec()
        });
        Self {
            level,
            pattern,
            radius,
            blurrer,
            whole,
        }
    }

    fn describe(&mut self, k: &KeyPoint) -> Descriptor {
        let (level, pattern) = (self.level, self.pattern);
        let (w, h) = level.image.dimensions();
        if let Some(pixels) = &self.whole {
            let window = Window {
                pixels,
                xs: 0..w as usize,
                ys: 0..h as usize,
            };
            return descriptor(level, &window, pattern, k);
        }
        let (x, y) = centre(level, k);
        let (xs, ys) = (around(x, self.radius, w), around(y, self.radius, h));
        let pixels = self.blurrer.patch(&level.image, xs.clone(), ys.clone());
        descriptor(level, &Window { pixels, xs, ys }, pattern, k)
    }
}

/// The descriptors of `keypoints`, each sampled on the level of its octave.
pub(super) fn describe(
    pyramid: &Pyramid<'_>,
    keypoints: &[KeyPoint],
    params: &OrbParams,
) -> Vec<Descriptor> {
    let pattern = pattern(params.patch_size);
    let mut counts = vec![0usize; pyramid.levels.len()];
    keypoints
        .iter()
        .for_each(|k| counts[k.octave as usize] += 1);
    let mut levels: Vec<Option<Describer<'_>>> = pyramid.levels.iter().map(|_| None).collect();
    keypoints
        .iter()
        .map(|k| {
            let octave = k.octave as usize;
            let level = &pyramid.levels[octave];
            if level.image.is_empty() {
                return Descriptor::default();
            }
            levels[octave]
                .get_or_insert_with(|| Describer::new(level, &pattern, counts[octave]))
                .describe(k)
        })
        .collect()
}
