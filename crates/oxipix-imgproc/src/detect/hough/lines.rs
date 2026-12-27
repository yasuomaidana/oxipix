//! The standard line transform: the votes of the edge pixels, then the peaks of the accumulator.
//!
//! The votes are counted one angle at a time, so that only one row of the accumulator is being written and the
//! arithmetic vectorises. Each angle owns its row, so with `parallel` the angles are split over the worker threads
//! with nothing to merge, and the counts do not depend on the number of threads.

use crate::bands::for_each_cell_band;
use image::GrayImage;
use std::cmp::Reverse;
#[cfg(any(test, target_arch = "x86_64"))]
use wide::{f32x4, i32x4};

/// Angles searched, one degree apart.
const ANGLES: usize = 180;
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

/// Every lane rounded to the nearest whole number, halves away from zero: `f32::round` of numbers below `2^31`.
///
/// Adding one half before the fraction is cut off would round the largest number below one half up; adding that number
/// itself does not.
#[cfg(any(test, target_arch = "x86_64"))]
#[inline(always)]
pub(super) fn nearest(v: f32x4) -> i32x4 {
    let sign = v & f32x4::splat(-0.0);
    (v + (sign | f32x4::splat(0.5f32.next_down()))).fast_trunc_int()
}

/// The cells of the points at `(x, y)`, where cell `origin` holds `rho = 0`.
///
/// The baseline of x86_64 has no instruction for `f32::round`: the loop for the other targets would call a function per
/// point there.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn cells(x: &[f32; BATCH], y: &[f32; BATCH], (sin, cos): (f32, f32), origin: i32) -> [i32; BATCH] {
    let mut cells = [0; BATCH];
    let points = x.as_chunks().0.iter().zip(y.as_chunks().0);
    for (cells, (&x, &y)) in cells.as_chunks_mut().0.iter_mut().zip(points) {
        let rho = f32x4::new(x) * f32x4::splat(cos) + f32x4::new(y) * f32x4::splat(sin);
        *cells = (nearest(rho) + i32x4::splat(origin)).to_array();
    }
    cells
}

/// The cells of the points at `(x, y)`, where cell `origin` holds `rho = 0`.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn cells(x: &[f32; BATCH], y: &[f32; BATCH], (sin, cos): (f32, f32), origin: i32) -> [i32; BATCH] {
    let mut cells = [0; BATCH];
    for ((cell, x), y) in cells.iter_mut().zip(x).zip(y) {
        *cell = (x * cos + y * sin).round() as i32 + origin;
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
    let (sin, cos) = angle;
    for (x, y) in last_x.iter().zip(last_y) {
        row[((x * cos + y * sin).round() as i32 + origin) as usize] += 1;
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

/// The peaks as `(votes, rho, theta)`, by angle and then by rho.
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
/// first. Lines with equal support are ordered by `theta` and then by `rho`, as in OpenCV. `rho` is in pixels and
/// `theta` in radians within `0..pi`.
#[must_use]
pub fn hough_lines(edges: &GrayImage, threshold: u32) -> Vec<(f32, f32)> {
    let (w, h) = (edges.width() as usize, edges.height() as usize);
    let rho_count = (w + h) * 2 + 1;
    let origin = ((rho_count - 1) / 2 + 1) as i32;
    let accumulator = accumulate(edges, rho_count + 2, origin);
    let mut found = peaks(&accumulator, rho_count, threshold);
    // Stable: equal votes stay in the order of the peaks.
    found.sort_by_key(|&(votes, ..)| Reverse(votes));
    found
        .into_iter()
        .map(|(_, rho, theta)| (rho, theta))
        .collect()
}
