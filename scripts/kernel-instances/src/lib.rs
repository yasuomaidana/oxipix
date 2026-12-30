//! The calls a user of oxipix-imgproc makes to the Gaussian and median filters, one function per call.
//!
//! `scripts/check-kernel-instances.sh` reads the size of everything this crate compiles: the kernels have to
//! stay inside oxipix-imgproc, so every function here has to stay small.

use image::{GrayImage, RgbImage};
use oxipix_imgproc::filter::{blur, median};

/// Gaussian blur of a grey picture, the radius from sigma.
pub fn gaussian_grey(grey: &GrayImage) -> GrayImage {
    blur::gaussian_blur(grey, 1.4)
}

/// Gaussian blur of a colour picture, the radius from sigma.
pub fn gaussian_rgb(rgb: &RgbImage) -> RgbImage {
    blur::gaussian_blur(rgb, 1.0)
}

/// Gaussian blur of a colour picture with a given radius.
pub fn gaussian_radius_rgb(rgb: &RgbImage) -> RgbImage {
    blur::gaussian_blur_radius(rgb, 1.1, 2)
}

/// Median 3x3 of one grey plane.
pub fn median3_grey(grey: &GrayImage) -> GrayImage {
    median::median_blur(grey, 1)
}

/// Median 5x5 of a colour picture.
pub fn median5_rgb(rgb: &RgbImage) -> RgbImage {
    median::median_blur(rgb, 2)
}
