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

/// A five-channel pixel, which the warps reject: they are specialised for 1 to 4 channels.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(transparent)]
struct Five([u8; 5]);

impl Pixel for Five {
    type Subpixel = u8;
    const CHANNEL_COUNT: u8 = 5;
    const COLOR_MODEL: &'static str = "five";
    fn channels(&self) -> &[u8] {
        &self.0
    }
    fn channels_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
    fn channels4(&self) -> (u8, u8, u8, u8) {
        unimplemented!()
    }
    fn from_channels(_: u8, _: u8, _: u8, _: u8) -> Self {
        unimplemented!()
    }
    fn from_slice(slice: &[u8]) -> &Self {
        assert_eq!(slice.len(), 5);
        // SAFETY: `Five` is a single `[u8; 5]`, and the slice holds exactly five values.
        unsafe { &*slice.as_ptr().cast::<Self>() }
    }
    fn from_slice_mut(slice: &mut [u8]) -> &mut Self {
        assert_eq!(slice.len(), 5);
        // SAFETY: as in `from_slice`.
        unsafe { &mut *slice.as_mut_ptr().cast::<Self>() }
    }
    fn to_rgb(&self) -> Rgb<u8> {
        unimplemented!()
    }
    fn to_rgba(&self) -> Rgba<u8> {
        unimplemented!()
    }
    fn to_luma(&self) -> Luma<u8> {
        unimplemented!()
    }
    fn to_luma_alpha(&self) -> LumaA<u8> {
        unimplemented!()
    }
    fn map<F: FnMut(u8) -> u8>(&self, _: F) -> Self {
        unimplemented!()
    }
    fn apply<F: FnMut(u8) -> u8>(&mut self, _: F) {
        unimplemented!()
    }
    fn map_with_alpha<F: FnMut(u8) -> u8, G: FnMut(u8) -> u8>(&self, _: F, _: G) -> Self {
        unimplemented!()
    }
    fn apply_with_alpha<F: FnMut(u8) -> u8, G: FnMut(u8) -> u8>(&mut self, _: F, _: G) {
        unimplemented!()
    }
    fn map2<F: FnMut(u8, u8) -> u8>(&self, _: &Self, _: F) -> Self {
        unimplemented!()
    }
    fn apply2<F: FnMut(u8, u8) -> u8>(&mut self, _: &Self, _: F) {
        unimplemented!()
    }
    fn invert(&mut self) {
        unimplemented!()
    }
    fn blend(&mut self, _: &Self) {
        unimplemented!()
    }
}

#[test]
#[should_panic(expected = "the warps take pixels of 1 to 4 channels")]
fn a_five_channel_picture_is_rejected() {
    let image = ImageBuffer::<Five, Vec<u8>>::from_pixel(4, 4, Five([1, 2, 3, 4, 5]));
    let _ = warp_affine(&image, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (4, 4));
}
