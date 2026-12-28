//! Two sections on one canvas: rows of the first, a cross-fade over the shared part and rows of the second.

use crate::simd::canvas::{Strip, paint};
use crate::simd::fade::{Alphas, fade};
use image::RgbaImage;
use std::ops::Range;

/// The part of `rows` inside `within`, counted from the start of `within`.
fn clip(rows: &Range<usize>, within: Range<usize>) -> Range<usize> {
    let to = |y: usize| y.clamp(within.start, within.end) - within.start;
    to(rows.start)..to(rows.end)
}

/// Row `y` of `img`.
fn row(img: &RgbaImage, y: usize) -> &[u8] {
    let stride = img.width() as usize * 4;
    &img.as_raw()[y * stride..][..stride]
}

/// Writes the given rows of `img`, each followed by the white that fills the canvas.
fn copy_padded(strip: &mut Strip, img: &RgbaImage, rows: Range<usize>, white: &[u8]) {
    let width = img.width() as usize;
    if white.is_empty() {
        strip.copy_rows(img, rows, 0..width);
        return;
    }
    for y in rows {
        strip.copy(row(img, y));
        strip.copy(white);
    }
}

/// `second` below `first`, sharing `overlap` rows, on a canvas of `size` that is as wide as the wider one. Neither
/// section is empty and both are at least `overlap` rows high.
pub(super) fn stitch_down(
    first: &RgbaImage,
    second: &RgbaImage,
    overlap: u32,
    size: (u32, u32),
) -> RgbaImage {
    let row_len = size.0 as usize * 4;
    let (end, overlap) = (first.height() as usize, overlap as usize);
    let seam = end - overlap;
    let (first_len, second_len) = (first.width() as usize * 4, second.width() as usize * 4);
    let common = first_len.min(second_len);
    let white = vec![255; row_len];
    paint(size, |rows, strip| {
        copy_padded(strip, first, clip(&rows, 0..seam), &white[first_len..]);
        for depth in clip(&rows, seam..end) {
            let alphas = Alphas::even(depth, overlap);
            let (below, above) = (row(first, seam + depth), row(second, depth));
            fade(strip, &below[..common], &above[..common], &alphas);
            // Beside a narrower first section the second one fades in over white.
            let beside = &white[common..second_len];
            fade(strip, beside, &above[common..], &alphas);
            strip.copy(&below[common..]);
        }
        let own = clip(&rows, end..size.1 as usize);
        let own = own.start + overlap..own.end + overlap;
        copy_padded(strip, second, own, &white[second_len..]);
    })
}

/// `second` to the right of `first`, sharing `overlap` columns, on a canvas of `size` that is as high as the higher
/// one. Neither section is empty and both are at least `overlap` columns wide.
pub(super) fn stitch_across(
    first: &RgbaImage,
    second: &RgbaImage,
    overlap: u32,
    size: (u32, u32),
) -> RgbaImage {
    let shared = overlap as usize * 4;
    let seam = first.width() as usize * 4 - shared;
    let white = vec![255; size.0 as usize * 4];
    let alphas = Alphas::ramp(overlap as usize);
    paint(size, |rows, strip| {
        for y in rows {
            let below = if y < first.height() as usize {
                row(first, y)
            } else {
                &white[..seam + shared]
            };
            if y < second.height() as usize {
                let above = row(second, y);
                strip.copy(&below[..seam]);
                fade(strip, &below[seam..], &above[..shared], &alphas);
                strip.copy(&above[shared..]);
            } else {
                strip.copy(below);
                strip.copy(&white[seam + shared..]);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{stitch_pair_horizontal, stitch_pair_vertical};
    use image::Rgba;
    use rstest::rstest;

    /// The picture with rows and columns exchanged.
    fn turned(img: &RgbaImage) -> RgbaImage {
        RgbaImage::from_fn(img.height(), img.width(), |x, y| *img.get_pixel(y, x))
    }

    /// The canvas pixel by pixel: `second` over `first` over white.
    fn plain(first: &RgbaImage, second: &RgbaImage, overlap: u32) -> RgbaImage {
        let seam = first.height() - overlap;
        let width = first.width().max(second.width());
        RgbaImage::from_fn(width, seam + second.height(), |x, y| {
            let white = Rgba([255; 4]);
            let below = *first.get_pixel_checked(x, y).unwrap_or(&white);
            let depth = y.wrapping_sub(seam);
            match second.get_pixel_checked(x, depth) {
                None => below,
                Some(above) if depth >= overlap => *above,
                Some(above) => {
                    let alpha = depth as f32 / overlap as f32;
                    let mix = |c: usize| {
                        ((1.0 - alpha) * f32::from(below[c]) + alpha * f32::from(above[c])) as u8
                    };
                    Rgba([mix(0), mix(1), mix(2), 255])
                }
            }
        })
    }

    #[rstest]
    #[case::the_same_width((21, 30), (21, 25), 11)]
    #[case::a_narrower_second((21, 30), (10, 25), 11)]
    #[case::a_wider_second((10, 30), (21, 25), 11)]
    #[case::nothing_shared((21, 30), (10, 25), 0)]
    #[case::everything_shared((21, 25), (21, 25), 25)]
    fn both_directions_give_the_plain_canvas(
        #[case] first: (u32, u32),
        #[case] second: (u32, u32),
        #[case] overlap: u32,
    ) {
        let picture = |(w, h): (u32, u32), k: u32| {
            RgbaImage::from_fn(w, h, |x, y| {
                Rgba([x * k, y * k, x * y + k, x + y].map(|v| (v * 7 % 256) as u8))
            })
        };
        let (first, second) = (picture(first, 5), picture(second, 11));
        let want = plain(&first, &second, overlap);
        let down = stitch_pair_vertical(&first, &second, overlap).unwrap();
        assert_eq!(down, want);
        let across = |a, b| stitch_pair_horizontal(&turned(a), &turned(b), overlap).unwrap();
        assert_eq!(turned(&across(&first, &second)), want);
    }

    #[test]
    fn an_empty_section_is_an_error_that_names_the_direction() {
        let (some, none) = (RgbaImage::new(3, 3), RgbaImage::new(3, 0));
        let down = stitch_pair_vertical(&some, &none, 1).unwrap_err();
        assert!(down.to_string().contains("vertical"));
        let across = stitch_pair_horizontal(&none, &some, 1).unwrap_err();
        assert!(across.to_string().contains("horizontal"));
    }
}
