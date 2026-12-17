//! Warps above the parallel threshold, called from outside a rayon pool: the path that takes the Apple worker
//! pool with `parallel` and `apple-pool`.

use image::{Rgb, RgbImage};
use oxipix_imgproc::geometry::warp::{warp_perspective, warp_perspective_into};

const SIZE: (u32, u32) = (700, 500);

fn colour(x: u32, y: u32) -> Rgb<u8> {
    let noise = (x * 7 + y * 13) ^ (x * y);
    Rgb([noise as u8, (noise >> 3) as u8, (x ^ y) as u8])
}

/// A shift by whole pixels, whose result needs no interpolation: the reference is exact.
#[test]
fn a_large_warp_from_outside_a_pool_shifts_every_row() {
    let source = RgbImage::from_fn(SIZE.0, SIZE.1, colour);
    let shift = [1.0, 0.0, -3.0, 0.0, 1.0, -2.0, 0.0, 0.0, 1.0];
    let want = RgbImage::from_fn(SIZE.0, SIZE.1, |x, y| {
        if x < 3 || y < 2 {
            Rgb([0, 0, 0])
        } else {
            colour(x - 3, y - 2)
        }
    });
    // Twice: the second call finds the workers awake.
    for _ in 0..2 {
        assert_eq!(warp_perspective(&source, &shift, SIZE), want);
    }
    let mut used = RgbImage::from_pixel(SIZE.0, SIZE.1, Rgb([9, 9, 9]));
    warp_perspective_into(&source, &shift, &mut used);
    assert_eq!(used, want);
}
