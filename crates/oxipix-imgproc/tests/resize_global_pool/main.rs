//! A resize too small to be split must not start rayon's global pool: a program can set that pool up only before its
//! first use. This is the only test of its binary, because any other could start the pool first.

#![cfg(feature = "parallel")]

use image::RgbaImage;
use oxipix_imgproc::geometry::resize::{ResizeCompat, resize, resize_area};

#[test]
fn small_resizes_leave_the_global_pool_to_the_program() {
    let image = RgbaImage::new(10, 10);
    for (width, height) in [(5, 5), (7, 3), (20, 20), (13, 17)] {
        for compat in [
            ResizeCompat::Portable,
            ResizeCompat::KleidiCv,
            ResizeCompat::Exact,
        ] {
            let _ = resize(&image, width, height, compat);
        }
        let _ = resize_area(&image, width, height);
    }
    let started = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build_global();
    assert!(started.is_ok(), "{started:?}");
}
