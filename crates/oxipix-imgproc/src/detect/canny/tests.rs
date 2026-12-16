//! The banded kernel against a plain scalar reference of the same definition, on every byte.

use super::*;
use crate::gradient::{sobel_x, sobel_y};
use crate::rows::with_min_elements;
use crate::testing::noise;
use image::Luma;
use rstest::rstest;

/// Every interior pixel of a `w` x `h` picture.
fn interior(w: i64, h: i64) -> impl Iterator<Item = (i64, i64)> {
    (1..h - 1).flat_map(move |y| (1..w - 1).map(move |x| (x, y)))
}

/// The candidates: 2 for strong, 1 for weak.
fn suppressed(gx: &Response, gy: &Response, (low, high): (f32, f32)) -> Vec<u8> {
    let (w, h) = (i64::from(gx.width()), i64::from(gx.height()));
    let at = |x: i64, y: i64| (y * w + x) as usize;
    let magnitude: Vec<f32> = gx
        .iter()
        .zip(gy.iter())
        .map(|(a, b)| (f32::from(*a) * f32::from(*a) + f32::from(*b) * f32::from(*b)).sqrt())
        .collect();
    let mut state = vec![0u8; magnitude.len()];
    for (x, y) in interior(w, h) {
        let i = at(x, y);
        let (dx, dy) = (i64::from(gx.as_raw()[i]), i64::from(gy.as_raw()[i]));
        let (u, v) = along(dx, dy);
        let m = magnitude[i];
        if m >= low && m >= magnitude[at(x - u, y - v)] && m > magnitude[at(x + u, y + v)] {
            state[i] = if m >= high { 2 } else { 1 };
        }
    }
    state
}

/// The step from a pixel to the later of the two neighbours it is compared with.
fn along(dx: i64, dy: i64) -> (i64, i64) {
    let steep = dy.abs() << 15;
    if steep < dx.abs() * 13_573 {
        (1, 0)
    } else if steep > dx.abs() * 79_109 {
        (0, 1)
    } else if (dx < 0) == (dy < 0) {
        (1, 1)
    } else {
        (-1, 1)
    }
}

/// Magnitude, suppression along the gradient and a flood repeated until nothing changes, one pixel at a time.
fn reference(gx: &Response, gy: &Response, low: f32, high: f32) -> Vec<u8> {
    let (w, h) = (i64::from(gx.width()), i64::from(gx.height()));
    let at = |x: i64, y: i64| (y * w + x) as usize;
    let mut state = suppressed(gx, gy, (low.min(high), low.max(high)));
    let mut changed = true;
    while changed {
        changed = false;
        for (x, y) in interior(w, h) {
            let near = (0..9).any(|k| state[at(x + k % 3 - 1, y + k / 3 - 1)] == 2);
            if state[at(x, y)] == 1 && near {
                state[at(x, y)] = 2;
                changed = true;
            }
        }
    }
    state
        .iter()
        .map(|s| if *s == 2 { 255 } else { 0 })
        .collect()
}

/// A response with values over the whole `i16` range, including both extremes.
fn wild(width: u32, height: u32, seed: u32) -> Response {
    let (high, low) = (noise(width, height, seed), noise(width, height, seed + 1));
    Response::from_fn(width, height, |x, y| {
        let (a, b) = (high.get_pixel(x, y).0[0], low.get_pixel(x, y).0[0]);
        Luma([match a {
            0..=3 => i16::MIN,
            4..=7 => i16::MAX,
            _ => i16::from_be_bytes([a, b]),
        }])
    })
}

/// Sequential and, with `parallel`, forced onto bands.
fn both_ways(run: impl Fn() -> GrayImage) -> [Vec<u8>; 2] {
    [run().into_raw(), with_min_elements(1, &run).into_raw()]
}

#[rstest]
#[case(3, 3)]
#[case(4, 97)]
#[case(67, 45)]
#[case(131, 80)]
fn pictures_give_the_edges_of_the_reference(#[case] width: u32, #[case] height: u32) {
    let image = noise(width, height, 7);
    let smooth = gaussian_blur(&image, SIGMA);
    let (gx, gy) = (sobel_x(&smooth), sobel_y(&smooth));
    for (low, high) in [(10.0, 30.0), (50.0, 150.0), (0.0, 0.0), (90.0, 40.5)] {
        let want = reference(&gx, &gy, low, high);
        for got in both_ways(|| canny(&image, low, high)) {
            assert_eq!(got, want, "{width}x{height} {low}..{high}");
        }
        for got in both_ways(|| canny_from_gradients(&gx, &gy, low, high)) {
            assert_eq!(got, want, "{width}x{height} {low}..{high}");
        }
    }
}

#[rstest]
#[case(20_000.0, 40_000.0)]
#[case(-5.0, 1.0)]
#[case(f32::NAN, f32::NAN)]
#[case(f32::NAN, 500.0)]
#[case(f32::INFINITY, f32::INFINITY)]
fn any_derivative_and_threshold_gives_the_edges_of_the_reference(
    #[case] low: f32,
    #[case] high: f32,
) {
    let (gx, gy) = (wild(59, 41, 3), wild(59, 41, 5));
    let want = reference(&gx, &gy, low, high);
    for got in both_ways(|| canny_from_gradients(&gx, &gy, low, high)) {
        assert_eq!(got, want);
    }
}

/// One strong pixel at an end of a weak line that runs through every band.
#[rstest]
#[case::from_the_top(1)]
#[case::from_the_bottom(198)]
fn a_weak_line_is_followed_across_bands(#[case] strong_row: u32) {
    let gx = Response::from_fn(5, 200, |x, y| {
        Luma([match (x, y) {
            (2, y) if y == strong_row => 100,
            (2, _) => 50,
            _ => 0,
        }])
    });
    let gy = Response::new(5, 200);
    for got in both_ways(|| canny_from_gradients(&gx, &gy, 40.0, 80.0)) {
        let edges = GrayImage::from_raw(5, 200, got).unwrap();
        for y in 1..199 {
            assert_eq!(edges.get_pixel(2, y).0[0], 255, "row {y}");
        }
    }
}
