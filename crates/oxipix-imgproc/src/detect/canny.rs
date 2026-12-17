//! Canny edge detector without trigonometry.
//!
//! The picture is smoothed (Gaussian, sigma 1.4), differentiated with the 3x3 Sobel kernels, and the gradient
//! direction is classified into four sectors by comparing `|gy|` with `tan(22.5 deg) * |gx|` in fixed point, as
//! OpenCV does. Pixels that are not the strongest along their gradient are dropped, and hysteresis grows the
//! edges from the strong pixels. Edge strength is `sqrt(gx^2 + gy^2)`, the definition `imageproc` uses
//! (`cv::Canny` with `L2gradient = true`).
//!
//! Derivatives, suppression and the flood run together on bands of rows (with `parallel`, on the worker threads).
//! Each band floods from its own strong pixels; a last flood from the pixels on the band borders follows the edges
//! that cross them, so the result does not depend on the number of bands.

mod flood;
mod rows;

use crate::bands::{filled, for_each_band, for_each_band_in_place};
use crate::blur::gaussian_blur;
use crate::gradient::Response;
use flood::{flood, strong};
use image::GrayImage;
use rows::{Candidates, Derivatives, sobel_row};
use std::sync::{Mutex, PoisonError};

const SIGMA: f32 = 1.4;

/// State of a pixel during non-maximum suppression and hysteresis. [`STRONG`] is also the value of an edge in the
/// result.
const WEAK: u8 = 1;
const STRONG: u8 = 255;

/// Pixels from which the rows are split into bands: about 3 ns of work each.
const PARALLEL_FROM: usize = 1 << 16;

/// Most bands of rows a picture is split into. The worker pool would cut a large picture into more, shorter
/// bands, and every band border is a seam that the last flood has to follow.
const MAX_BANDS: usize = 32;

/// Pixels from which the last pass, which only clears the weak pixels, is split too.
const CLEAR_PARALLEL_FROM: usize = 1 << 21;

/// The candidate map of the whole picture with the flood done, and only edges left non-zero.
fn edges(
    (width, height): (usize, usize),
    thresholds: (f32, f32),
    source: &impl Derivatives,
) -> Vec<u8> {
    if width < 3 || height < 3 {
        return vec![0; width * height];
    }
    let thresholds = (
        thresholds.0.min(thresholds.1),
        thresholds.0.max(thresholds.1),
    );
    // Strong pixels on the first and last row of each band.
    let seams = Mutex::new(Vec::new());
    let mut state = filled(width * height, |out| {
        // Rows in a unit of the bands: a picture is cut in at most `MAX_BANDS` of them.
        let unit = height.div_ceil(MAX_BANDS);
        for_each_band(PARALLEL_FROM, out, width * unit, |first, band| {
            let first = first * unit;
            let mut candidates = Candidates::new(source, (width, height), thresholds, first);
            let mut line = vec![0u8; width];
            let done = band.write_rows(width, |k, row| {
                candidates.row(first + k, &mut line);
                row.zip_from(&line, &line, |state, _| state)
            });
            let found = strong(done, 0);
            flood(done, width, found);
            let mut border = strong(&done[..width], first * width);
            let last = done.len() - width;
            border.extend(strong(&done[last..], first * width + last));
            seams
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .append(&mut border);
            done
        })
    });
    let seams = seams.into_inner().unwrap_or_else(PoisonError::into_inner);
    flood(&mut state, width, seams);
    for_each_band_in_place(CLEAR_PARALLEL_FROM, &mut state, width, |_, band| {
        for s in band {
            *s = if *s == STRONG { STRONG } else { 0 };
        }
    });
    state
}

fn picture(width: u32, height: u32, data: Vec<u8>) -> GrayImage {
    GrayImage::from_raw(width, height, data).expect("one byte per pixel")
}

/// Edges (255) of already computed Sobel responses, with hysteresis thresholds `low` and `high`.
#[must_use]
pub fn canny_from_gradients(gx: &Response, gy: &Response, low: f32, high: f32) -> GrayImage {
    let (width, height) = gx.dimensions();
    let size = (width as usize, height as usize);
    let (across, down) = (gx.as_raw().as_slice(), gy.as_raw().as_slice());
    let copy = |y: usize, x_out: &mut [i16], y_out: &mut [i16], _: &mut [i16]| {
        x_out.copy_from_slice(&across[y * size.0..][..size.0]);
        y_out.copy_from_slice(&down[y * size.0..][..size.0]);
    };
    picture(width, height, edges(size, (low, high), &copy))
}

/// Canny edges of `image`: Gaussian smoothing (sigma 1.4), Sobel, non-maximum suppression, hysteresis.
#[must_use]
pub fn canny(image: &GrayImage, low: f32, high: f32) -> GrayImage {
    let smooth = gaussian_blur(image, SIGMA);
    let (width, height) = smooth.dimensions();
    let size = (width as usize, height as usize);
    let pixels = smooth.as_raw().as_slice();
    let sobel = |y: usize, gx: &mut [i16], gy: &mut [i16], scratch: &mut [i16]| {
        sobel_row(pixels, size, y, (gx, gy), scratch);
    };
    picture(width, height, edges(size, (low, high), &sobel))
}

#[cfg(test)]
#[path = "canny/tests.rs"]
mod parity;

#[cfg(test)]
mod tests {
    use super::*;
    use image::Luma;
    use rstest::{fixture, rstest};

    /// A bright disc and a bright square on a dark background, with a gentle gradient.
    #[fixture]
    fn shapes() -> GrayImage {
        GrayImage::from_fn(96, 80, |x, y| {
            let (dx, dy) = (f32::from(x as u8) - 30.0, f32::from(y as u8) - 38.0);
            let disc = dx * dx + dy * dy < 22.0 * 22.0;
            let square = (56..88).contains(&x) && (20..60).contains(&y);
            Luma([if disc || square {
                210
            } else {
                30 + (x / 4) as u8
            }])
        })
    }

    /// Share of the edge pixels of `a` that have an edge pixel of `b` within one pixel (Chebyshev distance).
    fn near(a: &GrayImage, b: &GrayImage) -> (usize, usize) {
        let (w, h) = a.dimensions();
        let has_edge_near = |x: u32, y: u32| {
            (y.saturating_sub(1)..=(y + 1).min(h - 1)).any(|v| {
                (x.saturating_sub(1)..=(x + 1).min(w - 1)).any(|u| b.get_pixel(u, v).0[0] > 0)
            })
        };
        let edges: Vec<_> = a
            .enumerate_pixels()
            .filter(|(_, _, p)| p.0[0] > 0)
            .collect();
        (
            edges
                .iter()
                .filter(|(x, y, _)| has_edge_near(*x, *y))
                .count(),
            edges.len(),
        )
    }

    #[rstest]
    fn the_edges_follow_those_of_imageproc_within_a_pixel(shapes: GrayImage) {
        let image = shapes;
        let ours = canny(&image, 40.0, 120.0);
        let theirs = imageproc::edges::canny(&image, 40.0, 120.0);
        for (a, b) in [(&ours, &theirs), (&theirs, &ours)] {
            let (matched, total) = near(a, b);
            assert!(total > 100, "edges were found: {total}");
            assert!(
                matched as f32 / total as f32 > 0.9,
                "agreement {matched}/{total}"
            );
        }
    }

    #[test]
    fn flat_pictures_and_tiny_pictures_have_no_edges() {
        for (w, h) in [(20, 20), (2, 2), (1, 5), (0, 0)] {
            let edges = canny(&GrayImage::from_pixel(w, h, Luma([90])), 10.0, 30.0);
            assert!(edges.iter().all(|v| *v == 0));
        }
    }

    #[rstest]
    fn higher_thresholds_never_find_more_and_swapped_ones_are_reordered(shapes: GrayImage) {
        let image = shapes;
        let count = |low, high| canny(&image, low, high).iter().filter(|v| **v > 0).count();
        assert!(count(40.0, 120.0) >= count(80.0, 240.0));
        assert_eq!(count(120.0, 40.0), count(40.0, 120.0));
        assert!(count(0.0, 0.0) >= count(40.0, 120.0));
    }

    /// The middle pixel of a 3x3 window against the two neighbours at `(dx, dy)` of the gradient `(gx, gy)`.
    #[rstest]
    #[case(100, 10, (1, 0))]
    #[case(10, 100, (0, 1))]
    #[case(60, 60, (1, 1))]
    #[case(60, -60, (-1, 1))]
    #[case(-60, -60, (1, 1))]
    fn the_gradient_direction_picks_the_comparison_neighbours(
        #[case] gx: i16,
        #[case] gy: i16,
        #[case] (dx, dy): (isize, isize),
    ) {
        let compared = [4 + dx + 3 * dy, 4 - dx - 3 * dy];
        let kept = |high_where: &dyn Fn(isize) -> bool| {
            let mag: Vec<f32> = (0..9)
                .map(|i| {
                    if i != 4 && high_where(i) {
                        9.0
                    } else {
                        5.0 - f32::from(u8::from(i != 4))
                    }
                })
                .collect();
            let mut out = [7u8; 3];
            let rows = [&mag[..3], &mag[3..6], &mag[6..]];
            rows::suppress_row(rows, (&[gx; 3], &[gy; 3]), (1.0, 2.0), &mut out);
            assert_eq!((out[0], out[2]), (0, 0));
            out[1] == STRONG
        };
        assert!(kept(&|i| !compared.contains(&i)));
        for neighbour in compared {
            assert!(!kept(&|i| i == neighbour), "{neighbour}");
        }
    }

    #[test]
    fn weak_edges_survive_only_next_to_strong_ones() {
        let mut state = vec![0; 25];
        state[6] = STRONG;
        state[7] = WEAK;
        state[8] = WEAK;
        state[20] = WEAK;
        let found = strong(&state, 0);
        flood(&mut state, 5, found);
        assert_eq!((state[7], state[8], state[20]), (STRONG, STRONG, WEAK));
    }
}
