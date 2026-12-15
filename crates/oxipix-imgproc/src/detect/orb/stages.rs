//! The CPU half of ORB for a detector that finds corners and sums elsewhere, such as on a GPU: the layout of
//! the pyramid, the ranking of the corners and the points each descriptor samples. Not part of the stable API.

pub use super::level::Shape;
use super::{KeyPoint, OrbParams, Ranking, angle, describe, harris, level, math, simd};
use super::{smooth, turn};
use crate::detect::features::Corner;
use image::GrayImage;

/// A FAST corner of a level after non-maximum suppression, with the integer sums around it.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    /// Column in the level.
    pub x: u32,
    /// Row in the level.
    pub y: u32,
    /// FAST score.
    pub score: u32,
    /// The Harris sums of `ix * ix`, `iy * iy` and `ix * iy` over 7x7.
    pub sums: (i32, i32, i32),
    /// The moments `(m01, m10)` of the disc of the patch.
    pub moments: (i32, i32),
}

/// What every level of a picture looks like.
#[derive(Clone, Debug)]
pub struct Plan {
    /// The levels, the finest scale first.
    pub levels: Vec<Shape>,
    /// The half width of each row `0..=radius` of the disc whose moments orient a keypoint.
    pub half_widths: Vec<u32>,
}

impl Plan {
    /// The plan for a `size` picture and parameters that [`OrbParams::validate`] accepts.
    #[must_use]
    pub fn new(size: (u32, u32), params: &OrbParams) -> Self {
        let patch = angle::Patch::new(params.patch_size);
        Self {
            levels: level::shapes(size, params, params.n_levels),
            half_widths: patch.half_widths().iter().map(|&w| w as u32).collect(),
        }
    }
}

/// The keypoints of `candidates`, one list per level of `plan` in any order, as [`super::orb_detect`] ranks
/// them; `mask` as for [`super::orb_detect_and_compute_masked`].
#[must_use]
pub fn keypoints(
    plan: &Plan,
    candidates: Vec<Vec<Candidate>>,
    mask: Option<&GrayImage>,
    params: &OrbParams,
) -> Vec<KeyPoint> {
    let masks = mask.map(|m| level::masks(m, &plan.levels, params.first_level));
    let budgets = level::budgets(params);
    let levels = candidates.into_iter().zip(&plan.levels).zip(budgets);
    levels
        .enumerate()
        .flat_map(|(octave, ((mut found, shape), budget))| {
            // The order of a row-by-row scan, which decides between equally strong corners.
            found.sort_unstable_by_key(|c| (c.y, c.x));
            let allowed = |c: &Candidate| {
                masks
                    .as_ref()
                    .is_none_or(|m| m[octave].get_pixel(c.x, c.y).0[0] != 0)
            };
            let of = |k: &KeyPoint| {
                let at = found.binary_search_by_key(&(k.y as u32, k.x as u32), |c| (c.y, c.x));
                found[at.expect("a keypoint is one of the candidates")]
            };
            let ranking = Ranking {
                octave: octave as u32,
                scale: shape.scale,
                size: (shape.width, shape.height),
                budget,
                params,
            };
            let corners = found.iter().filter(|c| allowed(c)).map(|c| Corner {
                x: c.x,
                y: c.y,
                score: c.score,
            });
            ranking.run(
                corners,
                |k| harris::score(of(k).sums),
                |k| angle::direction(of(k).moments),
            )
        })
        .collect()
}

/// The sampling pattern of the descriptor, turned keypoint by keypoint.
pub struct Sampler {
    pattern: turn::Pattern,
}

impl Sampler {
    /// The pattern for `params`.
    #[must_use]
    pub fn new(params: &OrbParams) -> Self {
        Self {
            pattern: describe::pattern(params.patch_size),
        }
    }

    /// Writes the 512 pixel offsets `k` samples, `x` in the low and `y` in the high 16 bits, and returns the
    /// pixel of its level, of scale `scale`, that they are relative to. Offsets must fit 16 bits, which holds
    /// for patches up to 32 000 pixels.
    pub fn sample(&self, k: &KeyPoint, scale: f32, offsets: &mut [u32; 512]) -> (i32, i32) {
        let mut turned = turn::Offsets::default();
        simd::turn(&self.pattern, k.angle, &mut turned);
        for (out, (&x, &y)) in offsets.iter_mut().zip(turned.x.iter().zip(&turned.y)) {
            *out = (x as u32 & 0xFFFF) | ((y as u32) << 16);
        }
        let inverse = 1.0f32 / scale;
        let at = |v: f32| (v * inverse).round_ties_even() as i32;
        (at(k.x), at(k.y))
    }
}

/// The bits of the four taps of the descriptor's blur, from the outer to the middle one, as `f32`.
#[must_use]
pub fn blur_taps() -> [u32; 4] {
    smooth::TAPS
}

/// Whether this platform's OpenCV fuses the multiplications and additions of that blur.
#[must_use]
pub fn blur_is_fused() -> bool {
    math::filters_fuse()
}

#[cfg(test)]
mod tests;
