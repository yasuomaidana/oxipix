//! Binary masks drawn as text, for fixtures whose answers are worked out by hand.

use image::{GrayImage, Luma};

/// The mask drawn by `rows`: `#` is set (255), anything else is not (0).
pub fn draw(rows: &[&str]) -> GrayImage {
    GrayImage::from_fn(rows[0].len() as u32, rows.len() as u32, |x, y| {
        let set = rows[y as usize].as_bytes()[x as usize] == b'#';
        Luma([if set { 255 } else { 0 }])
    })
}

/// A picture of `size` with the rectangles `(left, top, width, height)` set.
pub fn rectangles(size: (u32, u32), rects: &[(u32, u32, u32, u32)]) -> GrayImage {
    GrayImage::from_fn(size.0, size.1, |x, y| {
        let set = rects
            .iter()
            .any(|r| (r.0..r.0 + r.2).contains(&x) && (r.1..r.1 + r.3).contains(&y));
        Luma([if set { 255 } else { 0 }])
    })
}
