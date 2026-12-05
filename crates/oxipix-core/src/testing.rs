//! Deterministic pictures and the parallel-threshold override for kernel tests.

use image::{GrayImage, Luma};

pub use crate::rows::with_min_elements;

/// Pseudo-random grey picture, so every window position sees different values.
#[must_use]
pub fn noise(w: u32, h: u32, seed: u32) -> GrayImage {
    let mut s = seed;
    GrayImage::from_fn(w, h, |_, _| {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        Luma([(s >> 24) as u8])
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_depends_on_the_seed_only() {
        assert_eq!(noise(8, 8, 3), noise(8, 8, 3));
        assert_ne!(noise(8, 8, 3), noise(8, 8, 4));
        assert_eq!(with_min_elements(0, || 5), 5);
    }
}
