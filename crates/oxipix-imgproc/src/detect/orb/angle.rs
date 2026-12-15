//! Orientation by the intensity centroid of the disc around a keypoint.

use super::KeyPoint;
use super::level::Level;
use super::math::fast_atan2;

/// The disc of radius `patch_size / 2`: the half width of each row `0..=radius`.
pub(super) struct Patch {
    half_widths: Vec<usize>,
}

impl Patch {
    /// The half widths as OpenCV computes them: rounded from the circle up to the diagonal, then mirrored about
    /// it so that the disc is symmetric.
    pub(super) fn new(patch_size: u32) -> Self {
        let radius = (patch_size / 2) as usize;
        let diagonal = radius as f32 * 2.0f32.sqrt() / 2.0;
        let (top, bottom) = ((diagonal + 1.0).floor() as usize, diagonal.ceil() as usize);
        let mut widths = vec![0usize; radius + 2];
        for (v, width) in widths.iter_mut().enumerate().take(top + 1) {
            *width = ((radius * radius).saturating_sub(v * v) as f64)
                .sqrt()
                .round_ties_even() as usize;
        }
        let mut mirrored = 0;
        for v in (bottom..=radius).rev() {
            while widths[mirrored] == widths[mirrored + 1] {
                mirrored += 1;
            }
            widths[v] = mirrored;
            mirrored += 1;
        }
        widths.truncate(radius + 1);
        Self {
            half_widths: widths,
        }
    }

    /// The half width of each row `0..=radius` of the disc.
    pub(super) fn half_widths(&self) -> &[usize] {
        &self.half_widths
    }

    /// The sums of `v * pixel` and `u * pixel` over the disc around `(x, y)`, `u` and `v` being the offsets
    /// from it.
    pub(super) fn moments(&self, level: &Level<'_>, at: (isize, isize)) -> (i32, i32) {
        let radius = self.half_widths.len() - 1;
        let mut buffer = Vec::new();
        let (pixels, stride) = level.square(at, radius, &mut buffer);
        let (mut m01, mut m10) = (0i32, 0i32);
        for j in 0..=2 * radius {
            let v = j as i32 - radius as i32;
            let half = self.half_widths[v.unsigned_abs() as usize];
            let row = &pixels[j * stride + radius - half..][..2 * half + 1];
            let (mut sum, mut weighted) = (0i32, 0i32);
            for (u, &value) in (-(half as i32)..).zip(row) {
                let value = i32::from(value);
                sum = sum.wrapping_add(value);
                weighted = weighted.wrapping_add(value.wrapping_mul(u));
            }
            m10 = m10.wrapping_add(weighted);
            m01 = m01.wrapping_add(sum.wrapping_mul(v));
        }
        (m01, m10)
    }

    /// The direction in degrees from a keypoint, in the coordinates of its level, to the centre of mass of the
    /// disc around it.
    pub(super) fn angle(&self, level: &Level<'_>, k: &KeyPoint) -> f32 {
        direction(self.moments(level, (k.x as isize, k.y as isize)))
    }
}

/// The direction in degrees of the centre of mass with the moments `(m01, m10)`.
pub(super) fn direction((m01, m10): (i32, i32)) -> f32 {
    fast_atan2(m01 as f32, m10 as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_disc_of_the_default_patch_is_opencvs() {
        let widths = Patch::new(31).half_widths;
        assert_eq!(
            widths,
            [15, 15, 15, 15, 14, 14, 14, 13, 13, 12, 11, 10, 9, 8, 6, 3]
        );
    }

    #[test]
    fn small_patches_have_a_disc_too() {
        assert_eq!(Patch::new(2).half_widths.len(), 2);
        assert_eq!(Patch::new(3).half_widths.len(), 2);
    }
}
