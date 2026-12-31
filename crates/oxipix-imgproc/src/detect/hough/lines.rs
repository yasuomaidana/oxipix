//! The standard line transform: the votes of the edge pixels, then the peaks of the accumulator.
//!
//! The votes are counted one angle at a time, so that only one row of the accumulator is being written and the
//! arithmetic vectorises. Each angle owns its row, so with `parallel` the angles are split over the worker threads
//! with nothing to merge, and the counts do not depend on the number of threads.

use super::super::orb::math::mul_add;
use super::params::{Grid, Line, LineError, LineParams};
use crate::bands::for_each_cell_band;
use image::GrayImage;
use std::cmp::Reverse;
#[cfg(target_arch = "x86_64")]
use wide::{f32x4, i32x4};

/// Votes from which the angles are split over the worker threads: about 1 ns of work each.
const PARALLEL_FROM: usize = 1 << 18;
/// Points whose cells are computed before their votes are counted.
const BATCH: usize = 4 * APART;
/// Points between two that are counted one after the other.
const APART: usize = 16;
/// Cells looked at together while looking for any that passes the threshold.
const GROUP: usize = 16;

/// Columns and rows of the non-zero pixels.
fn points(edges: &GrayImage) -> (Vec<f32>, Vec<f32>) {
    let (mut columns, mut rows) = (Vec::new(), Vec::new());
    let width = (edges.width() as usize).max(1);
    for (y, row) in edges.as_raw().chunks_exact(width).enumerate() {
        for (k, group) in row.chunks(GROUP).enumerate() {
            // Most of an edge map is empty.
            if group.iter().fold(0, |any, &v| any | v) == 0 {
                continue;
            }
            for (i, _) in group.iter().enumerate().filter(|(_, v)| **v != 0) {
                columns.push((k * GROUP + i) as f32);
                rows.push(y as f32);
            }
        }
    }
    (columns, rows)
}

/// Steps from the distance 0 to the line through `(x, y)`, rounded as OpenCV rounds: a half goes to the even number, and
/// the sum is taken with one rounding where its builds do so.
#[inline(always)]
fn steps(x: f32, y: f32, (sin, cos): (f32, f32)) -> i32 {
    mul_add(x, cos, y * sin).round_ties_even() as i32
}

/// The cells of the points at `(x, y)`, where cell `origin` holds `rho = 0`.
///
/// The baseline of x86_64 has no instruction for `f32::round_ties_even`: the loop for the other targets would call a
/// function per point there. Converting to an integer rounds the same way.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn cells(x: &[f32; BATCH], y: &[f32; BATCH], (sin, cos): (f32, f32), origin: i32) -> [i32; BATCH] {
    let mut cells = [0; BATCH];
    let points = x.as_chunks().0.iter().zip(y.as_chunks().0);
    for (cells, (&x, &y)) in cells.as_chunks_mut().0.iter_mut().zip(points) {
        let steps =
            f32x4::from_array(x) * f32x4::splat(cos) + f32x4::from_array(y) * f32x4::splat(sin);
        *cells = (steps.fast_round_int() + i32x4::splat(origin)).to_array();
    }
    cells
}

/// The cells of the points at `(x, y)`, where cell `origin` holds `rho = 0`.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn cells(x: &[f32; BATCH], y: &[f32; BATCH], angle: (f32, f32), origin: i32) -> [i32; BATCH] {
    let mut cells = [0; BATCH];
    for ((cell, &x), &y) in cells.iter_mut().zip(x).zip(y) {
        *cell = steps(x, y, angle) + origin;
    }
    cells
}

/// Adds the votes of the points at `(x, y)` for one angle to its row, where cell `origin` holds `rho = 0`.
///
/// Neighbouring points often vote for the same cell, and a processor has to finish one addition to a cell before the
/// next one to it. So the votes of a batch are not counted in the order of the points.
fn vote(row: &mut [u32], (x, y): (&[f32], &[f32]), angle: (f32, f32), origin: i32) {
    let ((x, last_x), (y, last_y)) = (x.as_chunks::<BATCH>(), y.as_chunks::<BATCH>());
    for (x, y) in x.iter().zip(y) {
        let cells = cells(x, y, angle, origin);
        let (parts, _) = cells.as_chunks::<APART>();
        for i in 0..APART {
            for part in parts {
                row[part[i] as usize] += 1;
            }
        }
    }
    for (&x, &y) in last_x.iter().zip(last_y) {
        row[(steps(x, y, angle) + origin) as usize] += 1;
    }
}

/// The accumulator: one row of cells per angle, between two empty rows. The first and last cell of each row are there
/// so that every cell between them has four neighbours.
fn accumulate(edges: &GrayImage, grid: &Grid) -> Vec<u32> {
    let (x, y) = points(edges);
    let (count, stride) = (grid.angles.len(), grid.stride());
    let mut accumulator = vec![0u32; (count + 2) * stride];
    let split = if x.len() * count >= PARALLEL_FROM {
        0
    } else {
        usize::MAX
    };
    let voted = &mut accumulator[stride..][..count * stride];
    for_each_cell_band(split, voted, stride, |first, rows| {
        for (row, &angle) in rows.chunks_exact_mut(stride).zip(&grid.angles[first..]) {
            vote(row, (&x, &y), angle, grid.origin() as i32);
        }
    });
    accumulator
}

/// Whether cell `at` passes `threshold` and is a local maximum of its four neighbours.
fn is_peak(accumulator: &[u32], at: usize, stride: usize, threshold: u32) -> bool {
    let v = accumulator[at];
    v > threshold
        && v > accumulator[at - 1]
        && v >= accumulator[at + 1]
        && v > accumulator[at - stride]
        && v >= accumulator[at + stride]
}

/// The peaks by angle and then by distance.
fn peaks(accumulator: &[u32], grid: &Grid, threshold: u32) -> Vec<Line> {
    let stride = grid.stride();
    let mut found = Vec::new();
    for n in 0..grid.angles.len() {
        let row = (n + 1) * stride;
        let inner = &accumulator[row + 1..][..grid.distances];
        for (k, group) in inner.chunks(GROUP).enumerate() {
            if group.iter().fold(0, |most, &v| most.max(v)) <= threshold {
                continue;
            }
            let cells = (k * GROUP + 1..).take(group.len());
            found.extend(
                cells
                    .filter(|at| is_peak(accumulator, row + at, stride, threshold))
                    .map(|at| grid.line(n, at, accumulator[row + at])),
            );
        }
    }
    found
}

/// The lines of `grid` with more than `threshold` votes, strongest first.
fn strongest(edges: &GrayImage, grid: &Grid, threshold: u32) -> Vec<Line> {
    let mut found = peaks(&accumulate(edges, grid), grid, threshold);
    // Stable: equal votes stay in the order of the peaks.
    found.sort_by_key(|line| Reverse(line.votes));
    found
}

/// Width plus height, which no distance from the origin exceeds.
fn sides(edges: &GrayImage) -> usize {
    edges.width() as usize + edges.height() as usize
}

/// Lines `(rho, theta)` supported by more than `threshold` edge pixels (non-zero pixels of `edges`), strongest
/// first. Lines with equal support are ordered by `theta` and then by `rho`, as in OpenCV. `rho` is in pixels and
/// `theta` in radians within `0..pi`.
///
/// These are the lines of [`hough_lines_with`] in steps of one pixel and one degree.
#[must_use]
pub fn hough_lines(edges: &GrayImage, threshold: u32) -> Vec<(f32, f32)> {
    let lines = strongest(edges, &Grid::whole(sides(edges)), threshold);
    lines.iter().map(|line| (line.rho, line.theta)).collect()
}

/// `cv::HoughLines` with chosen steps and a chosen range of angles: the lines supported by more than
/// `params.threshold` edge pixels (non-zero pixels of `edges`), strongest first, and lines with equal support by
/// `theta` and then by `rho`.
///
/// Lines, votes and order equal the official builds of OpenCV 5.1.0 on arm64 and on x86_64. The two can differ from each
/// other by single votes, because OpenCV does. Other targets follow x86_64.
///
/// Time and memory grow with the number of angles: a page of 2480x3508 pixels in steps of one pixel and a tenth of a
/// degree over half a turn needs 86 MB. On many short lines (print), bins near 45 degrees collect more votes than
/// others, because the diagonals of the pixel grid are only 0.71 pixels apart.
///
/// # Errors
///
/// [`LineError`] for steps that are not positive and finite, for angles that are not finite as an `f32` or in the wrong
/// order, and for steps so small that the votes for this picture need more than 256 MiB or that there are more than
/// 2^22 angles or distances ([`LineError::TooFine`]).
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::hough::{LineParams, hough_lines_with};
///
/// // A line that falls by one pixel in 20, which is 2.9 degrees.
/// let edges = GrayImage::from_fn(400, 60, |x, y| Luma([if y == 10 + x / 20 { 255 } else { 0 }]));
/// let params = LineParams {
///     rho: 1.0,
///     theta: 0.1f64.to_radians(),
///     min_theta: 80f64.to_radians(),
///     max_theta: 100f64.to_radians(),
///     threshold: 100,
/// };
/// let lines = hough_lines_with(&edges, &params)?;
/// assert!((lines[0].theta.to_degrees() - 92.9).abs() < 0.2);
/// # Ok::<(), oxipix_imgproc::hough::LineError>(())
/// ```
pub fn hough_lines_with(edges: &GrayImage, params: &LineParams) -> Result<Vec<Line>, LineError> {
    let grid = Grid::of(sides(edges), params)?;
    Ok(strongest(edges, &grid, params.threshold))
}

/// How sharply the edge pixels (non-zero pixels of `edges`) gather on lines, for every angle of `params`: the sum of the
/// squared votes of all distances with more than `params.threshold` votes, as `(theta, sum)`.
///
/// Every pixel votes once per angle, so an even spread gives the smallest sum. At the angle of parallel lines or of rows
/// of print the votes fall on few distances and the sum has a narrow peak. The shape of the picture and the pixel grid
/// alone give broad maxima, for example at 0, 45 and 90 degrees, so compare a peak with the angles beside it. Angles,
/// votes and limits are those of [`hough_lines_with`]. OpenCV has no such function: `cv::HoughLines` keeps the votes to itself.
///
/// # Errors
///
/// As [`hough_lines_with`].
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::hough::{LineParams, hough_sharpness};
///
/// // Rows of dashes that fall by one pixel in 20, which is 2.9 degrees.
/// let dashes = GrayImage::from_fn(400, 300, |x, y| {
///     Luma([if (20 * y + 400 - x) % 240 < 20 && x % 7 < 4 { 255 } else { 0 }])
/// });
/// let params = LineParams {
///     rho: 1.0,
///     theta: 0.1f64.to_radians(),
///     min_theta: 45f64.to_radians(),
///     max_theta: 135f64.to_radians(),
///     threshold: 0,
/// };
/// let sharpness = hough_sharpness(&dashes, &params)?;
/// let (theta, _) = sharpness.iter().max_by_key(|(_, sum)| sum).unwrap();
/// assert!((theta.to_degrees() - 92.9).abs() < 0.2);
/// # Ok::<(), oxipix_imgproc::hough::LineError>(())
/// ```
pub fn hough_sharpness(
    edges: &GrayImage,
    params: &LineParams,
) -> Result<Vec<(f32, u64)>, LineError> {
    let grid = Grid::of(sides(edges), params)?;
    let accumulator = accumulate(edges, &grid);
    let rows = accumulator.chunks_exact(grid.stride()).skip(1);
    let squares = |row: &[u32]| {
        let counted = row.iter().filter(|v| **v > params.threshold);
        counted.map(|&v| u64::from(v) * u64::from(v)).sum()
    };
    let angles = (0..grid.angles.len()).map(|n| grid.angle(n));
    Ok(angles.zip(rows.map(squares)).collect())
}
