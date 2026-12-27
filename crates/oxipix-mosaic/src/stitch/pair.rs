//! Two sections on one canvas: rows of the first, a cross-fade over the shared part and rows of the second.

use super::fade::{BLOCK, fade};
use crate::canvas::{Strip, paint};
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
        let mut line = vec![0; second_len];
        for depth in clip(&rows, seam..end) {
            let alphas = [[depth as f32 / overlap as f32; BLOCK]];
            let (below, above) = (row(first, seam + depth), row(second, depth));
            let (shared, beside) = line.split_at_mut(common);
            fade(shared, &below[..common], &above[..common], &alphas);
            // Beside a narrower first section the second one fades in over white.
            fade(
                beside,
                &white[common..second_len],
                &above[common..],
                &alphas,
            );
            strip.copy(&line);
            strip.copy(&below[common..]);
        }
        let own = clip(&rows, end..size.1 as usize);
        let own = own.start + overlap..own.end + overlap;
        copy_padded(strip, second, own, &white[second_len..]);
    })
}
