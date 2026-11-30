//! The warps take any 8-bit pixel type; every channel count must move pixels the same way.
#![cfg(feature = "imgproc")]

use image::{ImageBuffer, Luma, LumaA, Pixel, Rgb, Rgba};
use oxipix::imgproc::warp::{warp_affine, warp_perspective};

/// A picture whose channel `c` at column `x` holds `10 * x + c`.
fn ramp<P: Pixel<Subpixel = u8>>() -> ImageBuffer<P, Vec<u8>> {
    ImageBuffer::from_fn(8, 4, |x, _| {
        let channels: Vec<u8> = (0..P::CHANNEL_COUNT).map(|c| (10 * x) as u8 + c).collect();
        *P::from_slice(&channels)
    })
}

/// Moves every pixel two columns to the right with both warps and checks the channel values.
fn shifted_right<P: Pixel<Subpixel = u8> + PartialEq + std::fmt::Debug>() {
    let image = ramp::<P>();
    let affine = warp_affine(&image, &[1.0, 0.0, -2.0, 0.0, 1.0, 0.0], (8, 4));
    let projective = warp_perspective(
        &image,
        &[1.0, 0.0, -2.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        (8, 4),
    );
    assert_eq!(affine, projective);
    assert_eq!(affine.get_pixel(5, 2), image.get_pixel(3, 2));
    assert!(affine.get_pixel(1, 2).channels().iter().all(|v| *v == 0));
}

#[test]
fn grey_grey_alpha_rgb_and_rgba_pictures_are_warped_alike() {
    shifted_right::<Luma<u8>>();
    shifted_right::<LumaA<u8>>();
    shifted_right::<Rgb<u8>>();
    shifted_right::<Rgba<u8>>();
}
