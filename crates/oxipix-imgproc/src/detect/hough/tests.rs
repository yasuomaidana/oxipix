//! [`hough_lines_with`](super::hough_lines_with) against the plain transform, one pixel at a time: the same lines in the
//! same order, on one band and on many.

use super::{
    Line, LineError, LineParams, column_term, hough_lines, hough_lines_with, hough_sharpness,
    whole_angles,
};
use crate::detect::orb::math::mul_add;
use crate::rows::with_min_elements;
use image::{GrayImage, Luma};
use rstest::rstest;
use std::cmp::Reverse;
use std::f64::consts::PI;

/// Whole pixels and whole degrees.
const WHOLE: LineParams = LineParams {
    rho: 1.0,
    theta: PI / 180.0,
    min_theta: 0.0,
    max_theta: PI,
    threshold: 0,
};

/// The transform as OpenCV defines it: every edge pixel votes for every one of `angles` angles, then every cell is
/// compared with its four neighbours.
fn plain(edges: &GrayImage, p: &LineParams, angles: usize) -> Vec<Line> {
    let (rho, theta, low) = (p.rho as f32, p.theta as f32, p.min_theta as f32);
    let sides = (edges.width() + edges.height()) as f32;
    let rho_count = ((2.0 * sides + 1.0) / rho).round_ties_even() as usize;
    let half = rho_count.saturating_sub(1) / 2;
    let stride = rho_count + 2;
    let mut accumulator = vec![0u32; (angles + 2) * stride];
    let mut angle = low;
    for n in 1..=angles {
        let scaled = |v: f64| (v * f64::from(1.0 / rho)) as f32;
        let (sin, cos) = f64::from(angle).sin_cos();
        let (sin, cos) = (scaled(sin), scaled(cos));
        for (x, y, _) in edges.enumerate_pixels().filter(|(_, _, p)| p.0[0] != 0) {
            let r = mul_add(x as f32, cos, y as f32 * sin).round_ties_even() as isize;
            accumulator[n * stride + (r + half as isize + 1) as usize] += 1;
        }
        angle += theta;
    }
    let mut found = Vec::new();
    for (n, r) in (0..angles).flat_map(|n| (0..rho_count).map(move |r| (n, r))) {
        let at = (n + 1) * stride + r + 1;
        let v = accumulator[at];
        let above = [at - 1, at - stride].iter().all(|&i| v > accumulator[i]);
        let level = [at + 1, at + stride].iter().all(|&i| v >= accumulator[i]);
        if v > p.threshold && above && level {
            found.push(Line {
                rho: (r as f32 - half as f32) * rho,
                theta: mul_add(n as f32, theta, low),
                votes: v,
            });
        }
    }
    // Most votes first, then the smallest angle, then the smallest rho.
    found.sort_by_key(|line| Reverse(line.votes));
    found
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
    let whole = LineParams { threshold, ..WHOLE };
    let fine = LineParams {
        rho: 0.7,
        theta: 0.01,
        min_theta: -0.2,
        max_theta: 0.305,
        threshold,
    };
    for split in [usize::MAX, 1] {
        for (params, angles) in [(whole, 180), (fine, 51)] {
            assert_eq!(
                with_min_elements(split, || hough_lines_with(&edges, &params)),
                Ok(plain(&edges, &params, angles)),
                "split from {split}"
            );
        }
        let pairs: Vec<_> = plain(&edges, &whole, 180)
            .iter()
            .map(|line| (line.rho, line.theta))
            .collect();
        let lines = with_min_elements(split, || hough_lines(&edges, threshold));
        assert_eq!(lines, pairs, "split from {split}");
    }
}

/// The angles on both ends of the range, and the last one of half a turn.
#[rstest]
#[case::both_ends(0.25, 0.5, 1.0, vec![0.5, 0.75, 1.0])]
#[case::between_two_steps(0.25, 0.5, 1.2, vec![0.5, 0.75, 1.0])]
#[case::one_angle(0.25, 0.5, 0.5, vec![0.5])]
#[case::a_step_beyond_the_range(9.0, 0.5, 1.0, vec![0.5])]
#[case::half_a_turn(PI / 2.0, 0.0, PI, vec![0.0, 1.5707964])]
#[case::more_than_half_a_turn(PI / 2.0, 0.0, 5.0, vec![0.0, 1.5707964, std::f32::consts::PI, 4.712389])]
fn the_range_holds_both_ends_but_no_line_twice(
    #[case] theta: f64,
    #[case] min_theta: f64,
    #[case] max_theta: f64,
    #[case] want: Vec<f32>,
) {
    // One pixel votes once per angle, and distances of a hundredth keep the angles apart.
    let mut edges = GrayImage::new(40, 30);
    edges.put_pixel(20, 9, Luma([1]));
    let params = LineParams {
        rho: 0.01,
        theta,
        min_theta,
        max_theta,
        threshold: 0,
    };
    let lines = hough_lines_with(&edges, &params).unwrap();
    let angles: Vec<f32> = lines.iter().map(|line| line.theta).collect();
    assert_eq!(angles, want);
}

#[rstest]
#[case::no_rho(LineParams { rho: 0.0, ..WHOLE }, LineError::InvalidRho)]
#[case::rho_not_a_number(LineParams { rho: f64::NAN, ..WHOLE }, LineError::InvalidRho)]
#[case::rho_beyond_f32(LineParams { rho: 1e39, ..WHOLE }, LineError::InvalidRho)]
#[case::theta_backwards(LineParams { theta: -0.1, ..WHOLE }, LineError::InvalidTheta)]
#[case::theta_infinite(LineParams { theta: f64::INFINITY, ..WHOLE }, LineError::InvalidTheta)]
#[case::theta_below_f32(LineParams { theta: 1e-60, ..WHOLE }, LineError::InvalidTheta)]
#[case::range_backwards(LineParams { min_theta: 4.0, ..WHOLE }, LineError::InvalidRange)]
#[case::range_not_a_number(LineParams { max_theta: f64::NAN, ..WHOLE }, LineError::InvalidRange)]
#[case::range_infinite(LineParams { min_theta: f64::NEG_INFINITY, ..WHOLE }, LineError::InvalidRange)]
#[case::rho_too_fine(LineParams { rho: 7e-5, max_theta: 0.0, ..WHOLE }, LineError::TooFine)]
#[case::too_many_angles(LineParams { rho: 1e3, theta: 7e-7, ..WHOLE }, LineError::TooFine)]
#[case::beyond_f32(LineParams { min_theta: 1e39, max_theta: 1e39, ..WHOLE }, LineError::InvalidRange)]
#[case::ends_beyond_f32(LineParams { theta: 3e38, min_theta: 3e38, max_theta: 6.5e38, ..WHOLE }, LineError::InvalidRange)]
#[case::rho_as_fine_as_it_gets(LineParams { rho: 1e-45, ..WHOLE }, LineError::TooFine)]
#[case::theta_too_fine(LineParams { theta: 1e-5, ..WHOLE }, LineError::TooFine)]
#[case::theta_as_fine_as_it_gets(LineParams { theta: 1e-45, max_theta: 1e300, ..WHOLE }, LineError::TooFine)]
fn parameters_out_of_range_are_refused(#[case] params: LineParams, #[case] want: LineError) {
    let refused = hough_lines_with(&scattered(100, 50, 3), &params).unwrap_err();
    assert_eq!(refused, want);
    assert!(!refused.to_string().is_empty());
}

/// Against the votes of single angles, counted in `f64`.
#[rstest]
fn sharpness_sums_the_squared_votes_of_every_angle(#[values(0, 2)] threshold: u32) {
    let edges = scattered(40, 30, 4);
    let params = LineParams { threshold, ..WHOLE };
    for split in [usize::MAX, 1] {
        let sums = with_min_elements(split, || hough_sharpness(&edges, &params)).unwrap();
        assert_eq!(sums.len(), 180);
        for (n, &(theta, sum)) in sums.iter().enumerate().step_by(7) {
            assert_eq!(theta, n as f32 * WHOLE.theta as f32);
            let mut votes = [0u64; 200];
            let (sin, cos) = (n as f64 * WHOLE.theta).sin_cos();
            for (x, y, _) in edges.enumerate_pixels().filter(|(_, _, p)| p.0[0] != 0) {
                let rho = f64::from(x) * cos + f64::from(y) * sin;
                votes[(rho.round_ties_even() + 100.0) as usize] += 1;
            }
            let counted = votes.iter().filter(|v| **v > u64::from(threshold));
            assert_eq!(sum, counted.map(|v| v * v).sum::<u64>(), "angle {n}");
        }
    }
    let refused = LineParams { rho: 0.0, ..WHOLE };
    assert_eq!(
        hough_sharpness(&edges, &refused),
        Err(LineError::InvalidRho)
    );
}

/// What the device twin adds up, rounded once, is what the CPU rounds to a whole number.
#[test]
fn the_terms_for_the_device_add_up_to_the_distance() {
    let angles = whole_angles();
    assert_eq!(angles.len(), 180);
    for (n, &(sin, cos)) in angles.iter().enumerate() {
        for (x, y) in (0..1000u16)
            .step_by(37)
            .map(|x| (f32::from(x), f32::from(1003 - x)))
        {
            let sum = column_term(x, cos) + f64::from(y * sin);
            assert_eq!(sum as f32, mul_add(x, cos, y * sin), "{n} degrees, {x} {y}");
        }
    }
}

/// Steps so long that every pixel votes for a distance next to 0, on pictures of every small shape.
#[test]
fn long_steps_keep_every_vote_in_the_accumulator() {
    let edges = |i: u32| GrayImage::from_pixel(1 + i % 7, 1 + i / 7 * 9, Luma([1]));
    for (i, k) in (0..42).flat_map(|i| (1..200).step_by(6).map(move |k| (i, k))) {
        let params = LineParams {
            rho: f64::from(k) * 0.77,
            theta: 0.3,
            min_theta: -4.0,
            max_theta: 4.0,
            threshold: 0,
        };
        let lines = hough_lines_with(&edges(i), &params).unwrap();
        assert_eq!(lines, plain(&edges(i), &params, 27), "{i} {params:?}");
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
