//! The Harris response of a keypoint: 3x3 Sobel derivatives over the 7x7 pixels around it.

use super::KeyPoint;
use super::level::Level;
use super::math::mul_add;

/// The sums of `ix * ix`, `iy * iy` and `ix * iy` over the window around `(x, y)`.
fn sums(level: &Level<'_>, x: isize, y: isize) -> (i32, i32, i32) {
    let (mut a, mut b, mut c) = (0, 0, 0);
    for dy in -3..=3 {
        for dx in -3..=3 {
            let at = |i: isize, j: isize| i32::from(level.mirrored(x + dx + i, y + dy + j));
            let ix = 2 * (at(1, 0) - at(-1, 0)) + (at(1, -1) - at(-1, -1)) + (at(1, 1) - at(-1, 1));
            let iy = 2 * (at(0, 1) - at(0, -1)) + (at(-1, 1) - at(-1, -1)) + (at(1, 1) - at(1, -1));
            a += ix * ix;
            b += iy * iy;
            c += ix * iy;
        }
    }
    (a, b, c)
}

/// `det - 0.04 * trace^2` of the sums, scaled as OpenCV scales it.
pub(super) fn score((a, b, c): (i32, i32, i32)) -> f32 {
    let (a, b, c) = (a as f32, b as f32, c as f32);
    let determinant = mul_add(a, b, -(c * c));
    let trace = a + b;
    let scale = 1.0f32 / (4.0 * 7.0 * 255.0);
    let fourth = scale * scale * scale * scale;
    mul_add(-0.04 * trace, trace, determinant) * fourth
}

/// The response of a keypoint still in the coordinates of its level.
pub(super) fn response(level: &Level<'_>, k: &KeyPoint) -> f32 {
    score(sums(level, k.x as isize, k.y as isize))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_corner_scores_above_an_edge_and_a_flat_area_scores_zero() {
        assert_eq!(score((0, 0, 0)), 0.0);
        assert!(score((1000, 1000, 0)) > 0.0);
        assert!(score((1000, 0, 0)) < 0.0);
    }
}
