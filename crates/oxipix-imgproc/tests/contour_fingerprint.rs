//! Pins the exact output of `find_contours` and `approx_poly_dp` (point order, hierarchy and kept vertices) on
//! procedural pictures, so that faster kernels cannot change a single point.

use image::{GrayImage, Luma};
use oxipix_imgproc::contours::{Contour, Retrieval, approx_poly_dp, find_contours};
use rstest::rstest;

/// FNV-1a over 64-bit words.
fn mix(hash: u64, word: u64) -> u64 {
    (hash ^ word).wrapping_mul(0x0100_0000_01b3)
}

fn hash_points(seed: u64, points: &[(i32, i32)]) -> u64 {
    points
        .iter()
        .fold(mix(seed, points.len() as u64), |h, &(x, y)| {
            mix(mix(h, x as u64), y as u64)
        })
}

/// Everything about the borders, and about their polygons at three tolerances, closed and open.
fn fingerprint(found: &[Contour]) -> u64 {
    found.iter().fold(0xcbf2_9ce4_8422_2325, |h, c| {
        let parent = c.parent.map_or(0, |p| p as u64 + 1);
        let h = hash_points(mix(mix(h, u64::from(c.is_hole)), parent), &c.points);
        [0.0, 2.0, 7.5].into_iter().fold(h, |h, epsilon| {
            let closed = hash_points(h, &approx_poly_dp(&c.points, epsilon, true));
            hash_points(closed, &approx_poly_dp(&c.points, epsilon, false))
        })
    })
}

/// A deterministic picture: `noise` sets each pixel with probability `level / 256`.
fn noise(w: u32, h: u32, level: u32) -> GrayImage {
    let mut state = 0x9e37_79b9_u32;
    GrayImage::from_fn(w, h, |_, _| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        Luma([u8::from((state >> 24) < level) * 255])
    })
}

/// Nested square rings, so the hierarchy is many levels deep.
fn rings(size: u32) -> GrayImage {
    GrayImage::from_fn(size, size, |x, y| {
        let depth = x.min(y).min(size - 1 - x).min(size - 1 - y);
        Luma([u8::from(depth % 4 < 2) * 255])
    })
}

/// Rows of discs with holes, separated by blank rows, under one tall frame on the left.
fn pages(w: u32, h: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        let (dx, dy) = (i64::from(x % 23) - 11, i64::from(y % 23) - 11);
        let d = dx * dx + dy * dy;
        Luma([u8::from((9..=80).contains(&d)) * 255])
    })
}

/// A one-pixel frame around isolated dots: more borders than a 16-bit label can number, all inside one hole.
fn dotted_frame(size: u32) -> GrayImage {
    GrayImage::from_fn(size, size, |x, y| {
        let edge = x == 0 || y == 0 || x == size - 1 || y == size - 1;
        let dot = x > 1 && y > 1 && x < size - 2 && y < size - 2 && x % 2 == 0 && y % 2 == 0;
        Luma([u8::from(edge || dot) * 255])
    })
}

#[rstest]
#[case::sparse_noise(noise(131, 97, 60), 0x89d5_2e7c_ede7_0eec)]
#[case::dense_noise(noise(131, 97, 170), 0x11a2_7155_5c3d_11f4)]
#[case::large_noise(noise(701, 463, 128), 0x6b6e_f5bc_8b54_e440)]
#[case::deep_rings(rings(121), 0xb79e_1b97_32f9_091e)]
#[case::full(GrayImage::from_pixel(64, 48, Luma([1])), 0x3c9f_7d99_738a_46eb)]
#[case::discs(pages(640, 480), 0x2c0a_d4df_4a6a_9ce1)]
#[case::large_discs(pages(1920, 1080), 0xab7a_1c2e_048d_3a44)]
#[case::wide(noise(1500, 3, 128), 0x20ce_e23c_e90c_e484)]
#[case::tall(noise(1, 900, 128), 0x61d6_12a5_cba9_8eeb)]
#[case::many_borders(dotted_frame(421), 0xb9d0_9b6c_4713_7975)]
#[case::many_borders_sparse(noise(1920, 1080, 40), 0xf94e_e244_02d3_58a4)]
#[case::many_borders_dense(noise(1920, 1080, 128), 0x383a_50a9_644d_a5f8)]
#[case::many_holes(noise(1920, 1080, 200), 0xc0da_e3f7_bb60_fe37)]
fn outputs_are_unchanged(#[case] picture: GrayImage, #[case] expected: u64) {
    let got = [Retrieval::Tree, Retrieval::External]
        .map(|retrieval| fingerprint(&find_contours(&picture, retrieval)));
    let got = mix(mix(1, got[0]), got[1]);
    assert_eq!(got, expected, "{got:#x}");
}
