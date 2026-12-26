//! Output of `resize_area` against golden hashes of OpenCV 5.1.0 on x86_64. The columns are explained in the generator,
//! `tests/data/resize_area/gen_resize_area.py`.

mod common;

use common::{fnv, noise};
use image::{ImageBuffer, Luma, LumaA, Pixel, Rgb, Rgba};
use oxipix_imgproc::geometry::resize::resize_area;

const GOLDEN: &str = include_str!("data/resize_area/golden.csv");

/// The output for a source of `data`, as bytes.
fn resized<P: Pixel<Subpixel = u8>>(data: Vec<u8>, size: &[u32]) -> Vec<u8> {
    let image = ImageBuffer::<P, _>::from_raw(size[0], size[1], data).expect("whole pixels");
    resize_area(&image, size[2], size[3]).into_raw()
}

/// The hashes of the source and of the output of one golden case.
fn hashes(case: &str) -> String {
    let columns = case.split(',').take(6);
    let n: Vec<u32> = columns.map(|f| f.parse().expect("a number")).collect();
    let data = noise(n[1] as usize, n[2] as usize, n[0] as usize, n[5]);
    let source = fnv(&data);
    let resize = [
        resized::<Luma<u8>>,
        resized::<LumaA<u8>>,
        resized::<Rgb<u8>>,
        resized::<Rgba<u8>>,
    ];
    let out = resize[n[0] as usize - 1](data, &n[1..5]);
    format!("{source:016x},{:016x}", fnv(&out))
}

#[test]
fn every_golden_case_of_x86_64_is_reproduced_exactly() {
    let differs = |line: &&str| !line.ends_with(&hashes(line));
    let different: Vec<&str> = GOLDEN.lines().filter(differs).collect();
    assert!(different.is_empty(), "{different:#?}");
    assert_eq!(GOLDEN.lines().count(), 128);
}
