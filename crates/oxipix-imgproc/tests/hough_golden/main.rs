//! `hough_lines_with` against what `cv::HoughLines` of OpenCV 5.1.0 returns on this processor: the lines, their votes and
//! their order, with no tolerance. See `tests/data/hough/gen_hough_golden.py`.

use image::{GrayImage, Luma};
use oxipix_imgproc::hough::{Line, LineParams, hough_lines, hough_lines_with};

#[path = "../common/mod.rs"]
mod common;
use common::{fnv, noise};

/// Targets other than arm64 follow x86_64.
const GOLDENS: &str = if cfg!(target_arch = "aarch64") {
    include_str!("../data/hough/hough_arm64.csv")
} else {
    include_str!("../data/hough/hough_x86_64.csv")
};

/// The picture that `picture` of the generator makes.
fn picture(kind: &str, w: u32, h: u32) -> GrayImage {
    let speckled = |most: u8| {
        let grain = noise(w as usize, h as usize, 1, 1);
        GrayImage::from_fn(w, h, |x, y| {
            let ruled = (x + 23 * y) % 920 < 23 || (3 * x + 7 * y) % 1400 < 7;
            Luma([u8::from(ruled || grain[(y * w + x) as usize] < most)])
        })
    };
    match kind {
        "full" => GrayImage::from_pixel(w, h, Luma([255])),
        "grid" => GrayImage::from_fn(w, h, |x, y| {
            let ruled = (x + y).is_multiple_of(13) || y.is_multiple_of(9) || x.is_multiple_of(31);
            Luma([u8::from(ruled)])
        }),
        "sparse" => speckled(6),
        "dense" => speckled(100),
        other => panic!("no picture {other}"),
    }
}

/// The hash of the lines as OpenCV returns them: three `f32` each.
fn hash(lines: &[Line]) -> u64 {
    let numbers = lines.iter().map(|l| [l.rho, l.theta, l.votes as f32]);
    let bytes: Vec<u8> = numbers
        .flat_map(|line| line.map(f32::to_le_bytes))
        .flatten()
        .collect();
    fnv(&bytes)
}

#[test]
fn lines_votes_and_order_equal_opencv() {
    let mut whole = 0;
    let mut wrong = Vec::new();
    for case in GOLDENS.lines() {
        let f: Vec<&str> = case.split(',').collect();
        let number = |i: usize| f[i].parse::<f64>().unwrap();
        let edges = picture(f[0], number(1) as u32, number(2) as u32);
        let params = LineParams {
            rho: number(3),
            theta: number(4),
            min_theta: number(5),
            max_theta: number(6),
            threshold: number(7) as u32,
        };
        let lines = hough_lines_with(&edges, &params).unwrap();
        if lines.len().to_string() != f[8] || format!("{:016x}", hash(&lines)) != f[9] {
            wrong.push(case);
        }
        if (params.rho, params.theta, params.min_theta) == (1.0, 1f64.to_radians(), 0.0) {
            whole += 1;
            let pairs: Vec<_> = lines.iter().map(|l| (l.rho, l.theta)).collect();
            assert_eq!(hough_lines(&edges, params.threshold), pairs, "{case}");
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
    assert!(whole > 9, "{whole} cases in whole degrees");
}
