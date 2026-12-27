//! [`hough_lines`](super::hough_lines) against the plain transform, one pixel at a time: the same lines in the
//! same order, on one band and on many.

use super::hough_lines;
use super::lines::nearest;
use crate::rows::with_min_elements;
use image::{GrayImage, Luma};
use rstest::rstest;
use std::cmp::Reverse;
use wide::f32x4;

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
    // Most votes first, then the smallest angle, then the smallest rho, as in OpenCV.
    found.sort_by_key(|&(v, r, n)| (Reverse(v), n, r));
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

/// Every distance a picture of a million pixels a side can have, at and next to the halves.
#[test]
fn nearest_equals_round() {
    for v in (0..2_000_000u32).map(|n| n as f32 / 2.0) {
        let near = [v, -v, v.next_down(), -v.next_up()];
        let want = near.map(|v| v.round() as i32);
        assert_eq!(nearest(f32x4::new(near)).to_array(), want, "{v}");
    }
}

/// The circle transform as it was first written: every edge pixel votes for every radius, and every peak looks
/// at every edge pixel.
mod circles {
    use super::super::{Circle, CircleParams, hough_circles};
    use crate::blur::gaussian_blur;
    use crate::detect::canny::canny;
    use crate::gradient::{sobel_x, sobel_y};
    use crate::rows::with_min_elements;
    use image::{GrayImage, Luma};
    use rstest::rstest;

    /// The edge pixels and the accumulator, every pixel voting for every radius.
    fn votes(image: &GrayImage, p: &CircleParams) -> (Vec<(u32, u32)>, Vec<u32>) {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let edges = canny(image, p.canny_high / 2.0, p.canny_high);
        let smooth = gaussian_blur(image, 2.0);
        let (gx, gy) = (sobel_x(&smooth), sobel_y(&smooth));
        let mut accumulator = vec![0u32; w * h];
        let mut points = Vec::new();
        for i in (0..edges.as_raw().len()).filter(|&i| edges.as_raw()[i] != 0) {
            let (x, y) = (i % w, i / w);
            points.push((x as u32, y as u32));
            let (dx, dy) = (f32::from(gx.as_raw()[i]), f32::from(gy.as_raw()[i]));
            let norm = dx.hypot(dy).max(f32::MIN_POSITIVE);
            for (sign, r) in [1.0f32, -1.0]
                .into_iter()
                .flat_map(|s| (p.min_radius..=p.max_radius).map(move |r| (s, r as f32)))
            {
                let cx = (x as f32 + sign * r * (dx / norm)).round();
                let cy = (y as f32 + sign * r * (dy / norm)).round();
                if cx >= 0.0 && cy >= 0.0 && (cx as usize) < w && (cy as usize) < h {
                    accumulator[cy as usize * w + cx as usize] += 1;
                }
            }
        }
        (points, accumulator)
    }

    /// The cells above the threshold that are local maxima, strongest first.
    fn peaks(accumulator: &[u32], (w, h): (usize, usize), votes: u32) -> Vec<(u32, usize, usize)> {
        let mut found = Vec::new();
        for (y, x) in
            (1..h.saturating_sub(1)).flat_map(|y| (1..w.saturating_sub(1)).map(move |x| (y, x)))
        {
            let i = y * w + x;
            let v = accumulator[i];
            let above = v > accumulator[i - 1] && v > accumulator[i - w];
            let level = v >= accumulator[i + 1] && v >= accumulator[i + w];
            if v > votes && above && level {
                found.push((v, x, y));
            }
        }
        found.sort_by(|a, b| b.0.cmp(&a.0).then((a.2, a.1).cmp(&(b.2, b.1))));
        found
    }

    /// The radius with the most edge pixels at it and its two neighbours, every pixel looked at.
    fn radius(points: &[(u32, u32)], (x, y): (usize, usize), p: &CircleParams) -> Option<u32> {
        let mut bins = vec![0u32; p.max_radius as usize + 3];
        for &(px, py) in points {
            let d = ((px as f32 - x as f32).powi(2) + (py as f32 - y as f32).powi(2)).sqrt();
            if d >= p.min_radius as f32 - 1.0 && d <= p.max_radius as f32 + 1.0 {
                bins[(d.round() as usize).min(p.max_radius as usize + 2)] += 1;
            }
        }
        // The first radius to reach the largest count.
        let mut best = (p.min_radius as usize, 0);
        for r in p.min_radius as usize..=p.max_radius as usize {
            let count = bins[r - 1] + bins[r] + bins[r + 1];
            if count > best.1 {
                best = (r, count);
            }
        }
        (best.1 >= p.votes).then_some(best.0 as u32)
    }

    fn plain(image: &GrayImage, p: &CircleParams) -> Vec<Circle> {
        let size = (image.width() as usize, image.height() as usize);
        let (points, accumulator) = votes(image, p);
        let mut circles: Vec<Circle> = Vec::new();
        for (_, x, y) in peaks(&accumulator, size, p.votes) {
            let apart = circles
                .iter()
                .all(|c| (c.x - x as f32).hypot(c.y - y as f32) >= p.min_distance);
            if let Some(r) = radius(&points, (x, y), p).filter(|_| apart) {
                circles.push(Circle {
                    x: x as f32,
                    y: y as f32,
                    radius: r as f32,
                });
            }
        }
        circles
    }

    /// Soft-edged discs, some of them cut by the border, over a faint ramp.
    fn discs(width: u32, height: u32) -> GrayImage {
        let discs = [
            (40.0, 50.0, 20.0),
            (100.0, 60.0, 28.0),
            (5.0, 90.0, 18.0),
            (130.0, 100.0, 16.0),
            (70.0, 105.0, 15.0),
        ];
        GrayImage::from_fn(width, height, |x, y| {
            let inside = discs
                .iter()
                .any(|(cx, cy, r)| (x as f32 - cx).hypot(y as f32 - cy) <= *r);
            Luma([if inside { 220 } else { 20 + (x / 8) as u8 }])
        })
    }

    #[rstest]
    #[case::tutorial(140, 110, 15, 35, 60)]
    #[case::narrow_radii(140, 110, 16, 20, 40)]
    #[case::few_votes(140, 110, 10, 30, 12)]
    #[case::wide(300, 40, 15, 28, 30)]
    #[case::tall(40, 200, 15, 20, 20)]
    #[case::tiny(9, 7, 1, 3, 2)]
    #[case::empty(0, 0, 1, 3, 2)]
    fn circles_and_their_order_match_the_plain_transform(
        #[case] width: u32,
        #[case] height: u32,
        #[case] min_radius: u32,
        #[case] max_radius: u32,
        #[case] votes: u32,
    ) {
        let image = discs(width, height);
        let p = CircleParams {
            min_radius,
            max_radius,
            min_distance: 20.0,
            canny_high: 100.0,
            votes,
        };
        let want = if width == 0 {
            Vec::new()
        } else {
            plain(&image, &p)
        };
        for split in [usize::MAX, 1] {
            assert_eq!(
                with_min_elements(split, || hough_circles(&image, &p)),
                want,
                "split from {split}"
            );
        }
    }
}
