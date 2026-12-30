//! Prints the shortest time of every call of the library crate, in nanoseconds: `name time`.

use image::{GrayImage, RgbImage};
use std::time::Instant;

const SIDE: u32 = 512;
const REPEATS: usize = 30;

/// A byte that changes from pixel to pixel without a pattern the filters could use.
fn noise(x: u32, y: u32, c: u32) -> u8 {
    let mixed =
        (x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA6B) ^ c.wrapping_mul(0xC2B2_AE35))
            .wrapping_mul(0x27D4_EB2F);
    (mixed >> 24) as u8
}

/// The shortest of [`REPEATS`] runs of `call`, printed under `name`.
fn time<I, O>(name: &str, input: &I, call: fn(&I) -> O) {
    let shortest = (0..REPEATS)
        .map(|_| {
            let start = Instant::now();
            std::hint::black_box(call(std::hint::black_box(input)));
            start.elapsed().as_nanos()
        })
        .min()
        .expect("at least one repeat");
    println!("{name} {shortest}");
}

fn main() {
    let grey = GrayImage::from_fn(SIDE, SIDE, |x, y| image::Luma([noise(x, y, 0)]));
    let rgb = RgbImage::from_fn(SIDE, SIDE, |x, y| {
        image::Rgb([0, 1, 2].map(|c| noise(x, y, c)))
    });
    time("gaussian_grey", &grey, kernel_instances::gaussian_grey);
    time("gaussian_rgb", &rgb, kernel_instances::gaussian_rgb);
    time(
        "gaussian_radius_rgb",
        &rgb,
        kernel_instances::gaussian_radius_rgb,
    );
    time("median3_grey", &grey, kernel_instances::median3_grey);
    time("median5_rgb", &rgb, kernel_instances::median5_rgb);
}
