//! The sampling pattern turned by the angle of a keypoint.

use super::super::math::mul_add;

/// The 512 points of a pattern, one array per coordinate so that turning them vectorises.
pub(in crate::detect::orb) struct Pattern {
    pub(in crate::detect::orb) x: [f32; 512],
    pub(in crate::detect::orb) y: [f32; 512],
}

impl Pattern {
    pub(in crate::detect::orb) fn new(points: &[(i32, i32)]) -> Self {
        Self {
            x: std::array::from_fn(|i| points[i].0 as f32),
            y: std::array::from_fn(|i| points[i].1 as f32),
        }
    }
}

/// The pixel offsets of the turned points.
pub(in crate::detect::orb) struct Offsets {
    pub(in crate::detect::orb) x: [i32; 512],
    pub(in crate::detect::orb) y: [i32; 512],
}

impl Default for Offsets {
    fn default() -> Self {
        Self {
            x: [0; 512],
            y: [0; 512],
        }
    }
}

/// Turns `pattern` by `angle` degrees and rounds to the nearest pixel, ties to even.
#[inline(always)]
pub(in crate::detect::orb) fn turn_into(pattern: &Pattern, angle: f32, out: &mut Offsets) {
    let radians = angle * (std::f64::consts::PI / 180.0) as f32;
    let (cos, sin) = (radians.cos(), radians.sin());
    for i in 0..512 {
        let (px, py) = (pattern.x[i], pattern.y[i]);
        out.x[i] = mul_add(px, cos, -(py * sin)).round_ties_even() as i32;
        out.y[i] = mul_add(px, sin, py * cos).round_ties_even() as i32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quarter_turn_swaps_the_axes() {
        let points: Vec<(i32, i32)> = (0..512).map(|i| (i % 13, -(i % 7))).collect();
        let pattern = Pattern::new(&points);
        let mut turned = Offsets::default();
        turn_into(&pattern, 90.0, &mut turned);
        for (i, &(x, y)) in points.iter().enumerate() {
            assert_eq!((turned.x[i], turned.y[i]), (-y, x));
        }
    }
}
