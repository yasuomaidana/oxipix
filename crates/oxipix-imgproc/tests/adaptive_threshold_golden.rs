//! Output of `adaptive_threshold` against golden hashes of OpenCV 5.1.0. The columns are explained in the generator,
//! `tests/data/adaptive_threshold/gen_adaptive_threshold.py`.

mod common;

use common::{fnv, noise};
use image::GrayImage;
use oxipix_imgproc::threshold::adaptive_threshold;

const GOLDEN: &str = include_str!("data/adaptive_threshold/golden.csv");

/// The hashes of the source and of the output of one golden case.
fn hashes(case: &str) -> [String; 2] {
    let f: Vec<&str> = case.split(',').collect();
    let n = |i: usize| f[i].parse::<u32>().expect("a whole number");
    let (w, h, shift, base) = (n(0), n(1), n(3), n(4) as u8);
    let mut data = noise(w as usize, h as usize, 1, n(2));
    data.iter_mut().for_each(|v| *v = base + (*v >> shift));
    let image = GrayImage::from_raw(w, h, data).expect("one byte per pixel");
    let out = adaptive_threshold(&image, n(5), f[6].parse().expect("an offset"));
    [&image, &out].map(|picture| format!("{:016x}", fnv(picture)))
}

#[test]
fn every_golden_case_is_reproduced_exactly() {
    let different: Vec<&str> = GOLDEN
        .lines()
        .filter(|line| !line.ends_with(&hashes(line).join(",")))
        .collect();
    assert!(different.is_empty(), "{different:#?}");
    assert_eq!(GOLDEN.lines().count(), 105);
}
