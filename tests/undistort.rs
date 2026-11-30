//! `undistort` through the public API, for every pixel type it supports.
#![cfg(feature = "imgproc")]

use image::{GrayImage, ImageBuffer, Luma, LumaA, Pixel, Rgb, Rgba};
use oxipix::imgproc::undistort::{Distortion, Intrinsics, undistort};

/// The centre of a flat picture keeps its colour and a corner, which barrel distortion pulls from outside the
/// picture, turns black.
fn flat<P: Pixel<Subpixel = u8> + PartialEq + std::fmt::Debug>(pixel: P) {
    let img = ImageBuffer::from_pixel(60, 40, pixel);
    let out = undistort(
        &img,
        &Intrinsics::from_fov(60, 40, 1.0),
        &Distortion::barrel(0.5),
    );
    assert_eq!(*out.get_pixel(30, 20), pixel);
    assert!(out.get_pixel(0, 0).channels().iter().all(|&c| c == 0));
}

#[test]
fn grey_pictures() {
    flat(Luma([77]));
}

#[test]
fn grey_pictures_with_alpha() {
    flat(LumaA([77, 255]));
}

#[test]
fn rgb_pictures() {
    flat(Rgb([10, 20, 30]));
}

#[test]
fn rgba_pictures() {
    flat(Rgba([10, 20, 30, 255]));
}

#[test]
fn no_coefficients_keep_a_smooth_picture() {
    let img = GrayImage::from_fn(64, 48, |x, y| Luma([(30 + x * 2 + y) as u8]));
    let out = undistort(
        &img,
        &Intrinsics::from_fov(64, 48, 1.2),
        &Distortion::default(),
    );
    let worst = img
        .pixels()
        .zip(out.pixels())
        .map(|(a, b)| a.0[0].abs_diff(b.0[0]));
    assert!(worst.max().unwrap() <= 1);
}
