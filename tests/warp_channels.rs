//! The warps take any 8-bit pixel type; every channel count must move pixels the same way.
#![cfg(feature = "imgproc")]

use image::{ImageBuffer, Luma, LumaA, Pixel, Rgb, Rgba};
use oxipix::imgproc::warp::{
    remap, remap_into, warp_affine, warp_affine_into, warp_perspective, warp_perspective_into,
};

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

/// Noise in every channel, from a multiplicative hash of the position.
fn noise<P: Pixel<Subpixel = u8>>(w: u32, h: u32) -> ImageBuffer<P, Vec<u8>> {
    ImageBuffer::from_fn(w, h, |x, y| {
        let mut channels = [0u8; 4];
        for (c, value) in (0u32..).zip(&mut channels) {
            let hash = (x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ c)
                .wrapping_mul(0xC2B2_AE3D);
            *value = (hash >> 24) as u8;
        }
        *P::from_slice(&channels[..usize::from(P::CHANNEL_COUNT)])
    })
}

/// Bilinear sample of `image` at `(u, v)` in `f32`, or `None` outside the picture.
fn reference<P: Pixel<Subpixel = u8>>(
    image: &ImageBuffer<P, Vec<u8>>,
    (u, v): (f32, f32),
) -> Option<Vec<u8>> {
    let (w, h) = image.dimensions();
    if !(u >= 0.0 && v >= 0.0 && u <= (w - 1) as f32 && v <= (h - 1) as f32) {
        return None;
    }
    let (x0, y0) = (u as u32, v as u32);
    let (fx, fy) = (u - x0 as f32, v - y0 as f32);
    let at = |dx: u32, dy: u32, c: usize| {
        f32::from(
            image
                .get_pixel((x0 + dx).min(w - 1), (y0 + dy).min(h - 1))
                .channels()[c],
        )
    };
    let blend = |c| {
        let top = at(0, 0, c) + (at(1, 0, c) - at(0, 0, c)) * fx;
        let bottom = at(0, 1, c) + (at(1, 1, c) - at(0, 1, c)) * fx;
        (top + (bottom - top) * fy + 0.5) as u8
    };
    Some((0..usize::from(P::CHANNEL_COUNT)).map(blend).collect())
}

/// The largest channel difference between `out` and the `f32` bilinear blend at `position(x, y)`; outside
/// positions must give zero. Positions within 1/1000 pixel of the border are skipped: there the warps' own
/// `f32` arithmetic (a row-incremental map with one reciprocal) may fall on the other side of it.
fn worst_difference<P: Pixel<Subpixel = u8>>(
    image: &ImageBuffer<P, Vec<u8>>,
    out: &ImageBuffer<P, Vec<u8>>,
    position: impl Fn(u32, u32) -> (f32, f32),
) -> u8 {
    let mut worst = 0;
    let (w, h) = (image.width() as f32 - 1.0, image.height() as f32 - 1.0);
    let near = |a: f32, edge: f32| (a - edge).abs() < 1e-3;
    for (x, y, pixel) in out.enumerate_pixels() {
        let (u, v) = position(x, y);
        if near(u, 0.0) || near(v, 0.0) || near(u, w) || near(v, h) {
            continue;
        }
        let want = reference(image, (u, v)).unwrap_or_else(|| vec![0; pixel.channels().len()]);
        for (got, want) in pixel.channels().iter().zip(want) {
            worst = worst.max(got.abs_diff(want));
        }
    }
    worst
}

/// Perspective warp, affine warp and remap of a noise picture stay within one level of the `f32` blend.
fn within_one_level<P: Pixel<Subpixel = u8>>() {
    let image = noise::<P>(83, 61);
    let m = [0.9f32, 0.12, -3.0, -0.08, 1.05, 1.5, 0.0004, 0.0002, 1.0];
    let projective = |x: u32, y: u32| {
        let (x, y) = (x as f32, y as f32);
        let w = m[6] * x + m[7] * y + m[8];
        (
            (m[0] * x + m[1] * y + m[2]) / w,
            (m[3] * x + m[4] * y + m[5]) / w,
        )
    };
    let out = warp_perspective(&image, &m, (90, 70));
    assert!(worst_difference(&image, &out, projective) <= 1);
    let a = [0.8f32, -0.31, 9.25, 0.29, 0.83, -4.5];
    let affine = |x: u32, y: u32| {
        let (x, y) = (x as f32, y as f32);
        (a[0] * x + a[1] * y + a[2], a[3] * x + a[4] * y + a[5])
    };
    let out = warp_affine(&image, &a, (90, 70));
    assert!(worst_difference(&image, &out, affine) <= 1);
    let map: Vec<(f32, f32)> = (0..70)
        .flat_map(|y| (0..90).map(move |x| (x, y)))
        .map(|(x, y)| {
            let (u, v) = projective(x, y);
            (u + (x % 7) as f32 * 0.37 - 1.0, v - (y % 5) as f32 * 0.29)
        })
        .collect();
    let out = remap(&image, &map, (90, 70));
    assert!(worst_difference(&image, &out, |x, y| map[(y * 90 + x) as usize]) <= 1);
}

/// Remap with a map that moves every pixel two columns to the right, and one-pixel-wide sources.
fn remapped<P: Pixel<Subpixel = u8> + PartialEq + std::fmt::Debug>() {
    let image = ramp::<P>();
    let map: Vec<(f32, f32)> = (0..4)
        .flat_map(|y| (0..8).map(move |x| (x as f32 - 2.0, y as f32)))
        .collect();
    let shifted = warp_affine(&image, &[1.0, 0.0, -2.0, 0.0, 1.0, 0.0], (8, 4));
    assert_eq!(remap(&image, &map, (8, 4)), shifted);
    let column = ImageBuffer::<P, Vec<u8>>::from_fn(1, 3, |_, y| {
        *P::from_slice(&vec![y as u8 * 9; usize::from(P::CHANNEL_COUNT)])
    });
    let out = remap(&column, &[(0.0, 0.5), (0.0, 2.0), (0.5, 1.0)], (3, 1));
    assert_eq!(out.get_pixel(0, 0).channels()[0], 5);
    assert_eq!(out.get_pixel(1, 0).channels()[0], 18);
    assert_eq!(out.get_pixel(2, 0).channels()[0], 0);
}

/// The `_into` variants overwrite every byte of a used picture, outside pixels and empty sources included.
fn into_overwrites<P: Pixel<Subpixel = u8> + PartialEq + std::fmt::Debug>() {
    let image = ramp::<P>();
    let dirty = || {
        ImageBuffer::<P, Vec<u8>>::from_raw(6, 5, vec![77; 6 * 5 * usize::from(P::CHANNEL_COUNT)])
            .unwrap()
    };
    let a = [0.9f32, 0.2, -1.5, -0.1, 1.1, 0.5];
    let mut out = dirty();
    warp_affine_into(&image, &a, &mut out);
    assert_eq!(out, warp_affine(&image, &a, (6, 5)));
    let m = [1.0f32, 0.1, -2.0, 0.0, 1.0, 1.0, 0.01, 0.0, 1.0];
    let mut out = dirty();
    warp_perspective_into(&image, &m, &mut out);
    assert_eq!(out, warp_perspective(&image, &m, (6, 5)));
    let map = vec![(3.5f32, -1.0f32); 30];
    let mut out = dirty();
    remap_into(&ImageBuffer::<P, Vec<u8>>::new(0, 0), &map, &mut out);
    assert!(out.iter().all(|v| *v == 0));
}

/// Every check on one pixel type.
fn all_checks<P: Pixel<Subpixel = u8> + PartialEq + std::fmt::Debug>() {
    shifted_right::<P>();
    within_one_level::<P>();
    remapped::<P>();
    into_overwrites::<P>();
}

/// Each channel count moves pixels alike, stays within one level of the `f32` blend and remaps.
#[test]
fn grey_grey_alpha_rgb_and_rgba_pictures_are_warped_and_remapped_alike() {
    all_checks::<Luma<u8>>();
    all_checks::<LumaA<u8>>();
    all_checks::<Rgb<u8>>();
    all_checks::<Rgba<u8>>();
}

#[test]
#[should_panic(expected = "remap takes one source position per destination pixel")]
fn a_short_map_is_rejected() {
    let _ = remap(&ramp::<Luma<u8>>(), &[(0.0, 0.0)], (2, 2));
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
