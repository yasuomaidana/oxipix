//! The rotated BRIEF descriptor: 256 comparisons of pattern points turned by the angle of the keypoint.

use super::super::features::Descriptor;
use super::level::{Level, Pyramid};
use super::pattern::BIT_PATTERN_31;
use super::smooth::Blurrer;
use super::turn::{Offsets, Pattern};
use super::{KeyPoint, OrbParams, random, simd};
use std::ops::Range;

/// The 512 points of the pattern for `patch_size`.
pub(super) fn pattern(patch_size: u32) -> Pattern {
    let points: Vec<(i32, i32)> = if patch_size == 31 {
        BIT_PATTERN_31
            .iter()
            .map(|&(x, y)| (i32::from(x), i32::from(y)))
            .collect()
    } else {
        random::pattern(patch_size, 512)
    };
    Pattern::new(&points)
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
fn compare(points: &[u8; 512]) -> Descriptor {
    let pairs = points.as_chunks::<2>().0;
    std::array::from_fn(|word| {
        (0..64).fold(0u64, |bits, bit| {
            let [first, second] = pairs[word * 64 + bit];
            bits | u64::from(first < second) << bit
        })
    })
}

/// The smoothed pixels at the turned pattern points around `(x, y)`.
fn samples(
    level: &Level<'_>,
    window: &Window<'_>,
    (x, y): (isize, isize),
    offsets: &Offsets,
    radius: usize,
) -> [u8; 512] {
    let at = |i: usize| (offsets.x[i] as isize, offsets.y[i] as isize);
    match inside(window, x, y, radius) {
        // Every point is in the window, whatever the angle: no point needs looking at on its own.
        Some(middle) => {
            let stride = window.xs.len() as isize;
            std::array::from_fn(|i| {
                let (dx, dy) = at(i);
                window.pixels[(middle + dy * stride + dx) as usize]
            })
        }
        None => std::array::from_fn(|i| {
            let (dx, dy) = at(i);
            sample(level, window, x.saturating_add(dx), y.saturating_add(dy))
        }),
    }
}

/// How far from its keypoint any turned point of the pattern can be.
fn reach(pattern: &Pattern) -> usize {
    let far = pattern
        .x
        .iter()
        .zip(&pattern.y)
        .map(|(x, y)| x.hypot(*y))
        .fold(0.0, f32::max);
    far.ceil() as usize + 1
}

/// The keypoints of one level: how many, and the part of the level they sample.
#[derive(Clone, Default)]
struct Extent {
    count: usize,
    xs: Range<usize>,
    ys: Range<usize>,
}

impl Extent {
    fn add(&mut self, level: &Level<'_>, k: &KeyPoint, radius: usize) {
        let (w, h) = level.image.dimensions();
        let (x, y) = centre(level, k);
        let union = |a: &Range<usize>, b: Range<usize>| {
            if self.count == 0 {
                b
            } else {
                a.start.min(b.start)..a.end.max(b.end)
            }
        };
        let xs = union(&self.xs, around(x, radius, w));
        let ys = union(&self.ys, around(y, radius, h));
        (self.xs, self.ys) = (xs, ys);
        self.count += 1;
    }

    /// Whether blurring all of it once costs less than blurring around each keypoint.
    fn dense(&self, radius: usize) -> bool {
        let patch = (2 * radius + 1).saturating_pow(2);
        let area = self.xs.len().saturating_mul(self.ys.len());
        self.count.saturating_mul(patch) >= area
    }
}

/// The descriptors of the keypoints of one level.
struct Describer<'a> {
    level: &'a Level<'a>,
    pattern: &'a Pattern,
    radius: usize,
    blurrer: Blurrer,
    /// The part all keypoints sample, blurred once, when that is the cheaper way.
    shared: Option<(Vec<u8>, Extent)>,
}

impl<'a> Describer<'a> {
    fn new(level: &'a Level<'a>, pattern: &'a Pattern, extent: Extent) -> Self {
        let radius = reach(pattern);
        let mut blurrer = Blurrer::new();
        let shared = extent.dense(radius).then(|| {
            let pixels = blurrer.patch(&level.image, extent.xs.clone(), extent.ys.clone());
            (pixels.to_vec(), extent)
        });
        Self {
            level,
            pattern,
            radius,
            blurrer,
            shared,
        }
    }

    fn describe(&mut self, k: &KeyPoint) -> Descriptor {
        let (level, radius) = (self.level, self.radius);
        let at = centre(level, k);
        let mut offsets = Offsets::default();
        simd::turn(self.pattern, k.angle, &mut offsets);
        if let Some((pixels, extent)) = &self.shared {
            let (xs, ys) = (extent.xs.clone(), extent.ys.clone());
            let window = Window { pixels, xs, ys };
            return compare(&samples(level, &window, at, &offsets, radius));
        }
        let (w, h) = level.image.dimensions();
        let (xs, ys) = (around(at.0, radius, w), around(at.1, radius, h));
        let pixels = self.blurrer.patch(&level.image, xs.clone(), ys.clone());
        let window = Window { pixels, xs, ys };
        compare(&samples(level, &window, at, &offsets, radius))
    }
}

/// The descriptors of `keypoints`, each sampled on the level of its octave.
pub(super) fn describe(
    pyramid: &Pyramid<'_>,
    keypoints: &[KeyPoint],
    params: &OrbParams,
) -> Vec<Descriptor> {
    let pattern = pattern(params.patch_size);
    let radius = reach(&pattern);
    let mut extents = vec![Extent::default(); pyramid.levels.len()];
    for k in keypoints {
        let octave = k.octave as usize;
        extents[octave].add(&pyramid.levels[octave], k, radius);
    }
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
                .get_or_insert_with(|| Describer::new(level, &pattern, extents[octave].clone()))
                .describe(k)
        })
        .collect()
}
