//! The standard line transform: the votes of the edge pixels, then the peaks of the accumulator.
//!
//! The votes are counted one angle at a time, so that only one row of the accumulator is being written and the
//! arithmetic vectorises. Each angle owns its row, so with `parallel` the angles are split over the worker threads
//! with nothing to merge, and the counts do not depend on the number of threads.

use crate::bands::for_each_cell_band;
use image::GrayImage;

/// Angles searched, one degree apart.
const ANGLES: usize = 180;
/// Votes from which the angles are split over the worker threads: about 1 ns of work each.
const PARALLEL_FROM: usize = 1 << 18;
/// Points whose cells are computed together.
const BATCH: usize = 64;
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

/// Adds the votes of the points at `(x, y)` for one angle to its row, where cell `origin` holds `rho = 0`.
fn vote(row: &mut [u32], (x, y): (&[f32], &[f32]), (sin, cos): (f32, f32), origin: i32) {
    let mut cells = [0i32; BATCH];
    for (x, y) in x.chunks(BATCH).zip(y.chunks(BATCH)) {
        for ((cell, &x), &y) in cells.iter_mut().zip(x).zip(y) {
            *cell = (x * cos + y * sin).round() as i32 + origin;
        }
        for &cell in &cells[..x.len()] {
            row[cell as usize] += 1;
        }
    }
}

/// The accumulator: one row of `stride` cells per angle, between two empty rows. The first and last cell of each
/// row stay empty too, so that every cell has four neighbours.
fn accumulate(edges: &GrayImage, stride: usize, origin: i32) -> Vec<u32> {
    let (x, y) = points(edges);
    let angles: Vec<(f32, f32)> = (0..ANGLES)
        .map(|n| (n as f32).to_radians().sin_cos())
        .collect();
    let mut accumulator = vec![0u32; (ANGLES + 2) * stride];
    let split = if x.len() * ANGLES >= PARALLEL_FROM {
        0
    } else {
        usize::MAX
    };
    let voted = &mut accumulator[stride..][..ANGLES * stride];
    for_each_cell_band(split, voted, stride, |first, rows| {
        for (row, &angle) in rows.chunks_exact_mut(stride).zip(&angles[first..]) {
            vote(row, (&x, &y), angle, origin);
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

/// The peaks as `(votes, rho, theta)`.
fn peaks(accumulator: &[u32], rho_count: usize, threshold: u32) -> Vec<(u32, f32, f32)> {
    let stride = rho_count + 2;
    let half = (rho_count - 1) / 2;
    let mut found = Vec::new();
    for n in 0..ANGLES {
        let first = (n + 1) * stride + 1;
        for (k, group) in accumulator[first..][..rho_count].chunks(GROUP).enumerate() {
            if group.iter().fold(0, |most, &v| most.max(v)) <= threshold {
                continue;
            }
            let cells = (k * GROUP..).take(group.len());
            found.extend(
                cells
                    .filter(|r| is_peak(accumulator, first + r, stride, threshold))
                    .map(|r| {
                        let rho = r as f32 - half as f32;
                        (accumulator[first + r], rho, (n as f32).to_radians())
                    }),
            );
        }
    }
    found
}

/// Lines `(rho, theta)` supported by more than `threshold` edge pixels (non-zero pixels of `edges`), strongest
/// first. `rho` is in pixels and `theta` in radians within `0..pi`.
#[must_use]
pub fn hough_lines(edges: &GrayImage, threshold: u32) -> Vec<(f32, f32)> {
    let (w, h) = (edges.width() as usize, edges.height() as usize);
    let rho_count = (w + h) * 2 + 1;
    let origin = ((rho_count - 1) / 2 + 1) as i32;
    let accumulator = accumulate(edges, rho_count + 2, origin);
    let mut found = peaks(&accumulator, rho_count, threshold);
    found.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then(a.1.total_cmp(&b.1))
            .then(a.2.total_cmp(&b.2))
    });
    found
        .into_iter()
        .map(|(_, rho, theta)| (rho, theta))
        .collect()
}
