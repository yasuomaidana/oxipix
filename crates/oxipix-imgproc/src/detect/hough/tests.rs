//! [`hough_lines`](super::hough_lines) against the plain transform, one pixel at a time: the same lines in the
//! same order, on one band and on many.

use super::hough_lines;
use crate::rows::with_min_elements;
use image::{GrayImage, Luma};
use rstest::rstest;
use std::cmp::Reverse;

/// The transform as it is defined: every edge pixel votes for every angle, then every cell is compared with its
/// four neighbours.
fn plain(edges: &GrayImage, threshold: u32) -> Vec<(f32, f32)> {
    let (w, h) = (edges.width() as usize, edges.height() as usize);
    let (rho_count, angles) = ((w + h) * 2 + 1, 180usize);
    let half = (rho_count - 1) / 2;
    let stride = rho_count + 2;
    let mut accumulator = vec![0u32; (angles + 2) * stride];
    for (x, y, _) in edges.enumerate_pixels().filter(|(_, _, p)| p.0[0] != 0) {
        for n in 0..angles {
            let (sin, cos) = (n as f32).to_radians().sin_cos();
            let r = (x as f32 * cos + y as f32 * sin).round() as isize + half as isize;
            accumulator[(n + 1) * stride + r as usize + 1] += 1;
        }
    }
    let mut found = Vec::new();
    for n in 0..angles {
        for r in 0..rho_count {
            let at = (n + 1) * stride + r + 1;
            let v = accumulator[at];
            let above = [at - 1, at - stride].iter().all(|&i| v > accumulator[i]);
            let level = [at + 1, at + stride].iter().all(|&i| v >= accumulator[i]);
            if v > threshold && above && level {
                found.push((v, r, n));
            }
        }
    }
    // Most votes first, then the smallest rho, then the smallest angle.
    found.sort_by_key(|&(v, r, n)| (Reverse(v), r, n));
    found
        .into_iter()
        .map(|(_, r, n)| (r as f32 - half as f32, (n as f32).to_radians()))
        .collect()
}

/// About one pixel in `sparsity` set, scattered, with a diagonal through them.
fn scattered(width: u32, height: u32, sparsity: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        let mixed = (x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503_551))
            .wrapping_mul(2_246_822_519);
        let set = (mixed >> 16).is_multiple_of(sparsity) || x == y;
        Luma([if set { 1 + (x % 255) as u8 } else { 0 }])
    })
}

#[rstest]
#[case::empty(0, 0, 1)]
#[case::no_rows(9, 0, 1)]
#[case::one_pixel(1, 1, 1)]
#[case::one_row(70, 1, 2)]
#[case::one_column(1, 70, 2)]
#[case::narrower_than_a_group(13, 40, 3)]
#[case::full(33, 17, 1)]
#[case::wide(201, 64, 9)]
#[case::tall(50, 131, 5)]
fn lines_and_their_order_match_the_plain_transform(
    #[case] width: u32,
    #[case] height: u32,
    #[case] sparsity: u32,
    #[values(0, 3, 20)] threshold: u32,
) {
    let edges = scattered(width, height, sparsity);
    let want = plain(&edges, threshold);
    for split in [usize::MAX, 1] {
        assert_eq!(
            with_min_elements(split, || hough_lines(&edges, threshold)),
            want,
            "split from {split}"
        );
    }
}
