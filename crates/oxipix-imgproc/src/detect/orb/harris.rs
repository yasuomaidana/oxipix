//! The Harris response of a keypoint: 3x3 Sobel derivatives over the 7x7 pixels around it.

use super::KeyPoint;
use super::level::Level;
use super::math::mul_add;

/// The sums of `ix * ix`, `iy * iy` and `ix * iy` over the 7x7 window around `(x, y)`.
pub(super) fn sums(level: &Level<'_>, (x, y): (isize, isize)) -> (i32, i32, i32) {
    let mut buffer = Vec::new();
    let (pixels, stride) = level.square((x, y), 4, &mut buffer);
    // Nine pixels of nine rows, widened once.
    let rows: [[i32; 9]; 9] =
        std::array::from_fn(|j| std::array::from_fn(|i| i32::from(pixels[j * stride + i])));
    let (mut a, mut b, mut c) = (0, 0, 0);
    for three in rows.windows(3) {
        let [up, mid, down] = [three[0], three[1], three[2]];
        for i in 0..7 {
            let ix = 2 * (mid[i + 2] - mid[i]) + (up[i + 2] - up[i]) + (down[i + 2] - down[i]);
            let iy = 2 * (down[i + 1] - up[i + 1]) + (down[i] - up[i]) + (down[i + 2] - up[i + 2]);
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
    score(sums(level, (k.x as isize, k.y as isize)))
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
