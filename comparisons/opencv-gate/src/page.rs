//! Synthetic document pages: rows of small glyphs and ruled lines on unevenly lit paper with sensor noise.

use crate::inputs::noise;
use image::GrayImage;
use oxipix_imgproc::canny::canny;

/// Rows and columns of characters on a page.
const COLUMNS: u32 = 110;
const LINES: u32 = 64;
/// A pixel is ink or paper.
const INK: i32 = 40;
const PAPER: i32 = 235;
/// Largest darkening of the paper by the uneven light.
const SHADE: u32 = 60;

/// A repeatable number for the character at `(column, line)`.
fn hash(column: u32, line: u32) -> u32 {
    let mixed = column
        .wrapping_mul(374_761)
        .wrapping_add(line.wrapping_mul(668_265))
        .wrapping_mul(1_274_126_177);
    mixed ^ (mixed >> 13)
}

/// Whether `(x, y)` is ink: a 5x7 dot character in a 7x11 cell, or a rule under every 12th line.
fn is_ink((x, y): (u32, u32), (w, h): (u32, u32)) -> bool {
    let inside = |v: u32, n: u32| (n / 12..n - n / 12).contains(&v);
    if !inside(x, w) || !inside(y, h) {
        return false;
    }
    let (column, line) = (x * COLUMNS / w, y * LINES / h);
    let (dot_x, dot_y) = (x * COLUMNS * 7 / w % 7, y * LINES * 11 / h % 11);
    let glyph = hash(column, line);
    let ruled = line % 12 == 11;
    if ruled {
        return dot_y == 5;
    }
    // One character in eight is a space.
    dot_x < 5
        && dot_y < 7
        && !glyph.is_multiple_of(8)
        && (glyph >> ((dot_x + dot_y * 5) % 27 + 3)) & 1 == 1
}

/// The grey page.
fn grey(w: u32, h: u32) -> Vec<u8> {
    let grain = noise((w * h) as usize, 7);
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .zip(grain)
        .map(|((x, y), grain)| {
            let base = if is_ink((x, y), (w, h)) { INK } else { PAPER };
            let shade = (x * SHADE / w + y * SHADE / h) / 2;
            // Isolated specks, about one pixel in 4000 of the paper.
            let speck = if grain == 255 && x % 16 == 0 { 150 } else { 0 };
            (base - shade as i32 * base / 255 + i32::from(grain) / 16 - 8 - speck).clamp(0, 255)
                as u8
        })
        .collect()
}

/// `grey` as slightly yellow RGBA paper.
fn tinted(grey: &[u8]) -> Vec<u8> {
    let scaled = |v: u8, percent: u32| (u32::from(v) * percent / 100) as u8;
    grey.iter()
        .flat_map(|&v| [v, scaled(v, 98), scaled(v, 92), 255])
        .collect()
}

/// The page photographed on a dark desk that shows along all four edges.
fn on_desk(grey: &[u8], (w, h): (u32, u32)) -> Vec<u8> {
    let page = |v: u32, n: u32| (n / 16..n - n / 14).contains(&v);
    let mut desk = grey.to_vec();
    for (i, v) in desk.iter_mut().enumerate() {
        let (x, y) = (i as u32 % w, i as u32 / w);
        if !page(x, w) || !page(y, h) {
            *v = 20 + *v / 16;
        }
    }
    desk
}

/// Opaque RGBA texture that never repeats: random blocks of three sizes on top of each other.
fn scene(w: u32, h: u32) -> Vec<u8> {
    let block = |x: u32, y: u32, side: u32| hash(x / side + side * 5000, y / side) >> 8;
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .flat_map(|(x, y)| {
            let v = 20 + block(x, y, 97) % 90 + block(x, y, 31) % 80 + block(x, y, 11) % 60;
            [v as u8, (v * 9 / 10) as u8, (v * 8 / 10) as u8, 255]
        })
        .collect()
}

/// The outlines of everything on the page, as a deskew looks for them.
fn edges(grey: &[u8], (w, h): (u32, u32)) -> Vec<u8> {
    let page = GrayImage::from_raw(w, h, grey.to_vec()).expect("size");
    canny(&page, 50.0, 150.0).into_raw()
}

/// Every page input by name.
pub fn inputs(w: u32, h: u32) -> [(&'static str, Vec<u8>); 7] {
    let page = grey(w, h);
    let desk = on_desk(&page, (w, h));
    let mask =
        |v: &[u8], ink: fn(u8) -> bool| v.iter().map(|&p| if ink(p) { 255 } else { 0 }).collect();
    [
        ("text", mask(&page, |p| p < 128)),
        ("text_edges", edges(&page, (w, h))),
        ("bright", mask(&desk, |p| p > 60)),
        ("page_rgba", tinted(&page)),
        ("desk_rgba", tinted(&desk)),
        ("page", page),
        ("scene_rgba", scene(w, h)),
    ]
}
