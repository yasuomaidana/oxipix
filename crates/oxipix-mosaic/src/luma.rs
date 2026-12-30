//! Luminance calculation and channel mapping helpers.

use image::{GrayImage, RgbaImage};
use oxipix_core::pixels::{merge_with_rest, pixels_mut, split_with_rest};

pub use oxipix_core::luma::{rgb_to_luma_u8, rgba_to_luma_vec};

/// A per-channel transform: `(channel, plane)` to the new plane.
type ChannelMapper<'a> = dyn FnMut(usize, Vec<u8>) -> Vec<u8> + 'a;

/// Runs `f` over the first `N` channels of `img`, one planar buffer at a time: all planes are taken out in one pass and
/// put back in one, after the last call of `f`. Where the other channels are the same in every pixel, as the alpha of
/// an opaque picture is, the pass that puts them back writes whole pixels and does not read the picture.
///
/// A result whose length is not `width * height` is ignored and leaves that channel untouched.
fn map_channels<const N: usize>(img: &mut RgbaImage, f: &mut ChannelMapper) {
    let pixels = pixels_mut(img);
    let mut next = 0;
    let (planes, rest) = split_with_rest::<N>(pixels);
    let planes = planes.map(|plane| {
        let c = next;
        next += 1;
        let mapped = f(c, plane);
        if mapped.len() == pixels.len() {
            return mapped;
        }
        pixels.iter().map(|pixel| pixel[c]).collect()
    });
    merge_with_rest(pixels, planes.each_ref().map(Vec::as_slice), rest);
}

/// Defines a public channel mapper over the first `$n` channels.
macro_rules! channel_mapper {
    ($(#[$doc:meta])* $name:ident, $n:literal) => {
        $(#[$doc])*
        pub fn $name<F>(img: &mut RgbaImage, mut f: F)
        where
            F: FnMut(usize, &[u8], usize, usize) -> Vec<u8>,
        {
            let (width, height) = (img.width() as usize, img.height() as usize);
            map_channels::<$n>(img, &mut |c, plane| f(c, &plane, width, height));
        }
    };
}

channel_mapper!(
    /// Maps each RGB color channel (indices 0..3) independently through a transforming closure.
    ///
    /// A closure that needs the plane as a picture has to copy it; [`map_rgb_planes`] hands it over instead.
    ///
    /// The picture is written after the last call, so it is unchanged when the closure panics.
    map_rgb_channels,
    3
);
channel_mapper!(
    /// Maps each RGBA channel (indices 0..4) independently through a transforming closure.
    ///
    /// The picture is written after the last call, so it is unchanged when the closure panics.
    map_rgba_channels,
    4
);

/// [`map_rgb_channels`] for a closure that works on pictures, such as the filters of `oxipix_imgproc`: it gets each
/// plane as its own [`GrayImage`], without a copy, and may change it in place and return it.
///
/// A result of another size is ignored and leaves that channel untouched. The alpha channel stays as it is. The picture
/// is written after the last call, so it is unchanged when the closure panics.
///
/// # Examples
///
/// ```
/// use image::{Rgba, RgbaImage};
/// use oxipix_imgproc::blur::box_blur;
/// use oxipix_mosaic::map_rgb_planes;
///
/// let mut page = RgbaImage::from_pixel(8, 8, Rgba([10, 20, 30, 40]));
/// map_rgb_planes(&mut page, |_channel, plane| box_blur(&plane, 2));
/// assert_eq!(page.get_pixel(3, 3), &Rgba([10, 20, 30, 40]));
/// ```
pub fn map_rgb_planes<F>(img: &mut RgbaImage, mut f: F)
where
    F: FnMut(usize, GrayImage) -> GrayImage,
{
    let size = img.dimensions();
    map_channels::<3>(img, &mut |c, plane| {
        let plane = GrayImage::from_raw(size.0, size.1, plane).expect("one byte per pixel");
        let mapped = f(c, plane);
        // An empty plane has the wrong length for every picture but an empty one.
        if mapped.dimensions() == size {
            mapped.into_raw()
        } else {
            Vec::new()
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Luma, Rgba};
    use rstest::rstest;

    fn invert(_: usize, buf: &[u8], _: usize, _: usize) -> Vec<u8> {
        buf.iter().map(|v| 255 - v).collect()
    }

    type Plane = fn(usize, &[u8], usize, usize) -> Vec<u8>;

    fn inverted(map: fn(&mut RgbaImage, Plane)) -> Rgba<u8> {
        let mut img = RgbaImage::from_pixel(3, 2, Rgba([10, 20, 30, 77]));
        map(&mut img, invert);
        *img.get_pixel(1, 1)
    }

    #[test]
    fn rgb_mapping_leaves_alpha_alone() {
        assert_eq!(inverted(map_rgb_channels), Rgba([245, 235, 225, 77]));
    }

    #[test]
    fn rgba_mapping_reaches_alpha() {
        assert_eq!(inverted(map_rgba_channels), Rgba([245, 235, 225, 178]));
    }

    #[test]
    fn a_result_of_the_wrong_length_is_ignored() {
        let mut img = RgbaImage::from_pixel(2, 2, Rgba([1, 2, 3, 4]));
        map_rgba_channels(&mut img, |_, _, _, _| vec![9]);
        assert_eq!(img.get_pixel(1, 1), &Rgba([1, 2, 3, 4]));
        // One wrong result does not touch the others.
        map_rgba_channels(&mut img, |c, plane, _, _| {
            if c == 1 {
                vec![]
            } else {
                invert(c, plane, 2, 2)
            }
        });
        assert_eq!(img.get_pixel(1, 1), &Rgba([254, 2, 252, 251]));
    }

    /// A picture with a different value in every channel of neighbouring pixels.
    fn picture(width: u32, height: u32) -> RgbaImage {
        RgbaImage::from_fn(width, height, |x, y| {
            let v = (x * 7 + y * 13) as u8;
            Rgba([v, v.wrapping_mul(3), 255 - v, v ^ 0x55])
        })
    }

    /// The closure sees the planes in order, as they were, with the size of the picture.
    #[rstest]
    #[case(0, 3)]
    #[case(1, 1)]
    #[case(97, 61)]
    fn the_closure_gets_every_plane_once(#[case] width: u32, #[case] height: u32) {
        let img = picture(width, height);
        let wanted = |c: usize| img.pixels().map(|p| p[c]).collect::<Vec<u8>>();
        let (mut mapped, mut seen) = (img.clone(), Vec::new());
        map_rgb_channels(&mut mapped, |c, plane, w, h| {
            assert_eq!((w, h), (width as usize, height as usize));
            assert_eq!(plane, wanted(c));
            seen.push(c);
            invert(c, plane, w, h)
        });
        assert_eq!(seen, [0, 1, 2]);
        let mut pictures = img.clone();
        map_rgb_planes(&mut pictures, |c, mut plane| {
            assert_eq!(plane.dimensions(), (width, height));
            assert_eq!(*plane.as_raw(), wanted(c));
            plane.iter_mut().for_each(|v| *v = 255 - *v);
            plane
        });
        let inverted = |p: &Rgba<u8>| Rgba([255 - p[0], 255 - p[1], 255 - p[2], p[3]]);
        let by_pixel = RgbaImage::from_fn(width, height, |x, y| inverted(img.get_pixel(x, y)));
        assert_eq!((&mapped, &pictures), (&by_pixel, &by_pixel));
    }

    /// An alpha that is the same in every pixel is written back without reading the picture; one pixel with another
    /// alpha, wherever it is, makes the picture one that is read.
    #[rstest]
    #[case::opaque(&[])]
    #[case::first_pixel(&[(0, 0)])]
    #[case::last_pixel(&[(96, 60)])]
    #[case::last_row(&[(0, 60), (50, 60), (96, 60)])]
    #[case::middle(&[(48, 30)])]
    fn alpha_stays_whether_it_varies_or_not(#[case] marked: &[(u32, u32)]) {
        let mut img = picture(97, 61);
        img.pixels_mut().for_each(|pixel| pixel[3] = 255);
        for &(x, y) in marked {
            img.get_pixel_mut(x, y)[3] = 7;
        }
        let inverted = |p: &Rgba<u8>| Rgba([255 - p[0], 255 - p[1], 255 - p[2], p[3]]);
        let by_pixel = RgbaImage::from_fn(97, 61, |x, y| inverted(img.get_pixel(x, y)));
        let (mut mapped, mut pictures, mut all) = (img.clone(), img.clone(), img.clone());
        map_rgb_channels(&mut mapped, invert);
        map_rgb_planes(&mut pictures, |_, mut plane| {
            plane.iter_mut().for_each(|v| *v = 255 - *v);
            plane
        });
        assert_eq!((&mapped, &pictures), (&by_pixel, &by_pixel));
        // A plane that is refused keeps its bytes, also when the picture is not read.
        map_rgb_channels(&mut all, |c, plane, w, h| match c {
            1 => Vec::new(),
            _ => invert(c, plane, w, h),
        });
        let partly = |p: &Rgba<u8>| Rgba([255 - p[0], p[1], 255 - p[2], p[3]]);
        assert_eq!(
            all,
            RgbaImage::from_fn(97, 61, |x, y| partly(img.get_pixel(x, y)))
        );
    }

    #[test]
    fn a_panic_in_the_closure_leaves_the_picture_unchanged() {
        let mut img = RgbaImage::from_pixel(3, 2, Rgba([10, 20, 30, 77]));
        let before = img.clone();
        let last_panics = |c, plane: &[u8], w, h| {
            assert!(c < 2, "the last call");
            invert(c, plane, w, h)
        };
        let call = std::panic::AssertUnwindSafe(|| map_rgb_channels(&mut img, last_panics));
        assert!(std::panic::catch_unwind(call).is_err());
        assert_eq!(img, before);
    }

    /// A turned picture has as many pixels as the plane, but not its size.
    #[test]
    fn a_plane_of_another_size_is_ignored() {
        let mut img = picture(6, 4);
        let before = img.clone();
        // One wrong result does not touch the others.
        map_rgb_planes(&mut img, |c, plane| match c {
            1 => GrayImage::from_pixel(4, 6, Luma([9])),
            _ => plane,
        });
        assert_eq!(img, before);
    }
}
