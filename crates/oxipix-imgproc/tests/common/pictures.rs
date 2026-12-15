//! The inputs of the ORB goldens, built as `tests/data/orb/gen_orb_golden.cpp` builds them.

use crate::common::{mix32, noise};
use image::{GrayImage, Luma};
use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};

/// A gradient, 400 rectangles and +-4 of noise.
pub fn scene(w: u32, h: u32, seed: u32) -> GrayImage {
    let mut image = GrayImage::from_fn(w, h, |x, y| Luma([64 + (((x + 2 * y) >> 3) % 64) as u8]));
    let mut n = 0u32;
    let mut next = || {
        n = n.wrapping_add(1);
        mix32(seed.wrapping_add(0x9e37_79b9u32.wrapping_mul(n - 1)))
    };
    for _ in 0..400 {
        let (rw, rh) = (4 + next() % 37, 4 + next() % 37);
        let (x0, y0) = (next() % w, next() % h);
        let v = (next() % 256) as u8;
        for y in y0..h.min(y0 + rh) {
            for x in x0..w.min(x0 + rw) {
                image.put_pixel(x, y, Luma([v]));
            }
        }
    }
    for (i, p) in image.pixels_mut().enumerate() {
        let jitter =
            mix32((seed ^ 0xa5a5_a5a5).wrapping_add((i as u32).wrapping_mul(0x9e37_79b9))) % 9;
        p.0[0] = (i32::from(p.0[0]) + jitter as i32 - 4).clamp(0, 255) as u8;
    }
    image
}

/// Nearest-neighbour rotation about the centre in 16.16 fixed point.
fn rotate(s: &GrayImage, cos: i64, sin: i64) -> GrayImage {
    let (w, h) = (i64::from(s.width()), i64::from(s.height()));
    GrayImage::from_fn(s.width(), s.height(), |x, y| {
        let (dx, dy) = (2 * i64::from(x) - (w - 1), 2 * i64::from(y) - (h - 1));
        let u = cos * dx + sin * dy + ((w - 1) << 16);
        let v = -sin * dx + cos * dy + ((h - 1) << 16);
        let (sx, sy) = ((u + (1 << 16)) >> 17, (v + (1 << 16)) >> 17);
        let inside = sx >= 0 && sy >= 0 && sx < w && sy < h;
        if inside {
            *s.get_pixel(sx as u32, sy as u32)
        } else {
            Luma([0])
        }
    })
}

fn shrink(s: &GrayImage, w: u32, h: u32) -> GrayImage {
    resize(s, w, h, ResizeCompat::Exact)
}

/// The transformation named `name` in a golden.
pub fn transform(s: &GrayImage, name: &str) -> GrayImage {
    match name {
        "rot30" => rotate(s, 56756, 32768),
        "rot90" => rotate(s, 0, 65536),
        "rot180" => rotate(s, -65536, 0),
        "half" => shrink(s, s.width().div_ceil(2), s.height().div_ceil(2)),
        "s144" => shrink(s, s.width() * 25 / 36, s.height() * 25 / 36),
        _ => s.clone(),
    }
}

/// The untransformed input named `generator`.
pub fn input(generator: &str, w: u32, h: u32, seed: u32) -> GrayImage {
    let file = |name: &str| {
        let path = format!("{}/tests/data/orb/{name}.png", env!("CARGO_MANIFEST_DIR"));
        image::open(path).expect("a sample picture").into_luma8()
    };
    match generator {
        "scene" => scene(w, h, seed),
        "noise" => GrayImage::from_raw(w, h, noise(w as usize, h as usize, 1, seed)).unwrap(),
        name => file(name),
    }
}
