//! Early-exit scalar FAST 9-16 kernel matching OpenCV's `FAST_t` reference algorithm.
//!
//! Used when the picture is too narrow for a vector block or when the target lacks hardware 128-bit SIMD
//! instructions (where `wide::u8x16` would emulate every lane without short-circuiting).

use super::super::features::Corner;
use super::{Scan, ring_rows};
use std::ops::Range;

/// Maps `255 + ring - centre` to `1` (darker than `centre - threshold`), `2` (brighter than
/// `centre + threshold`), or `0` (within the threshold).
fn threshold_table(threshold: u8) -> [u8; 512] {
    let t = i32::from(threshold);
    std::array::from_fn(|i| {
        let diff = i as i32 - 255;
        if diff < -t {
            1
        } else if diff > t {
            2
        } else {
            0
        }
    })
}

/// Opposite-pair early reject: returns bit `1` if every opposite pair has a dark pixel, bit `2` if every
/// opposite pair has a bright pixel (both bits may be set), or `0` if no arc of nine is possible.
#[inline(always)]
fn candidate(tab: &[u8], ring: &[&[u8]; 16], col: usize) -> u8 {
    let t = |k: usize| tab[usize::from(ring[k][col])];
    let d = t(0) | t(8);
    if d == 0 {
        return 0;
    }
    let d = d & (t(4) | t(12));
    if d == 0 {
        return 0;
    }
    let d = d & (t(2) | t(10)) & (t(6) | t(14));
    if d == 0 {
        return 0;
    }
    d & (t(1) | t(9)) & (t(3) | t(11)) & (t(5) | t(13)) & (t(7) | t(15))
}

/// Whether the ring at `col` has nine contiguous pixels with `bit` set (wrapping from 15 to 0).
#[inline(always)]
fn has_arc(tab: &[u8], ring: &[&[u8]; 16], col: usize, bit: u8) -> bool {
    let mut bits = 0u32;
    for (k, row) in ring.iter().enumerate() {
        bits |= u32::from((tab[usize::from(row[col])] & bit) != 0) << k;
    }
    let mut m = bits | (bits << 16);
    m &= m >> 1;
    m &= m >> 2;
    m &= m >> 4;
    (m & (m >> 1)) != 0
}

/// Returns `1` for a dark corner, `2` for a bright corner, or `0` if neither has a contiguous arc of nine.
/// A 16-pixel ring cannot contain both a dark and a bright arc of nine.
#[inline(always)]
fn corner_kind(tab: &[u8], ring: &[&[u8]; 16], col: usize, mask: u8) -> u8 {
    if mask & 1 != 0 && has_arc(tab, ring, col, 1) {
        1
    } else if mask & 2 != 0 && has_arc(tab, ring, col, 2) {
        2
    } else {
        0
    }
}

/// Largest, over all sixteen arcs of nine in `d`, of the smallest difference in the arc, floored at `floor`.
#[inline(always)]
fn best_arc(d: &[u8; 16], floor: u8) -> u8 {
    let mut two = [0u8; 8];
    for i in 0..8 {
        two[i] = d[2 * i + 1].min(d[(2 * i + 2) & 15]);
    }
    let mut four = [0u8; 8];
    for i in 0..8 {
        four[i] = two[i].min(two[(i + 1) & 7]);
    }
    let mut best = floor;
    for i in 0..8 {
        let eight = four[i].min(four[(i + 2) & 7]);
        let ends = d[2 * i].max(d[(2 * i + 9) & 15]);
        best = best.max(eight.min(ends));
    }
    best
}

/// Strength (`1..=255`, i.e. OpenCV score + 1) of a confirmed corner pixel of polarity `kind` (`1` dark, `2` bright).
#[inline(always)]
fn corner_strength(center: u8, ring: &[&[u8]; 16], col: usize, kind: u8, threshold: u8) -> u8 {
    let d: [u8; 16] = if kind == 1 {
        std::array::from_fn(|k| center.saturating_sub(ring[k][col]))
    } else {
        std::array::from_fn(|k| ring[k][col].saturating_sub(center))
    };
    best_arc(&d, threshold)
}

/// Writes the corner strengths of row `y` into `scores`, clearing only the columns recorded in `xs` from the
/// previous call, and records the new corner columns in ascending order.
fn scan_row(scan: &Scan<'_>, y: usize, table: &[u8; 512], scores: &mut [u8], xs: &mut Vec<usize>) {
    for x in xs.drain(..) {
        scores[x] = 0;
    }
    if !(3..scan.height - 3).contains(&y) {
        return;
    }
    let (centre, ring) = ring_rows(scan, y);
    for (col, &p) in centre.iter().enumerate() {
        let tab = &table[255 - usize::from(p)..];
        let mask = candidate(tab, &ring, col);
        if mask == 0 {
            continue;
        }
        let kind = corner_kind(tab, &ring, col, mask);
        if kind != 0 {
            let x = col + 3;
            scores[x] = corner_strength(p, &ring, col, kind, scan.threshold);
            xs.push(x);
        }
    }
}

/// Every corner of `rows`.
fn all(scan: &Scan<'_>, rows: Range<usize>, table: &[u8; 512]) -> Vec<Corner> {
    let mut corners = Vec::new();
    let mut scores = vec![0u8; scan.width];
    let mut xs = Vec::new();
    for y in rows {
        scan_row(scan, y, table, &mut scores, &mut xs);
        for &x in &xs {
            corners.push(Corner {
                x: x as u32,
                y: y as u32,
                score: u32::from(scores[x]) - 1,
            });
        }
    }
    corners
}

/// Whether column `x` in the middle row of `scores` has a positive OpenCV score strictly above all eight
/// neighbours.
#[inline(always)]
fn is_maximum(scores: &[Vec<u8>; 3], x: usize) -> bool {
    let around = scores[0][x - 1]
        .max(scores[0][x])
        .max(scores[0][x + 1])
        .max(scores[1][x - 1].max(scores[1][x + 1]))
        .max(scores[2][x - 1].max(scores[2][x]).max(scores[2][x + 1]));
    // Strength 1 is score 0, which never exceeds a neighbour's score.
    scores[1][x] > around.max(1)
}

/// The corners of `rows` that strictly beat their eight neighbours, using a sparse 3-row ring buffer.
fn maxima(scan: &Scan<'_>, rows: Range<usize>, table: &[u8; 512]) -> Vec<Corner> {
    let mut corners = Vec::new();
    let mut scores: [Vec<u8>; 3] = std::array::from_fn(|_| vec![0u8; scan.width]);
    let mut xs: [Vec<usize>; 3] = std::array::from_fn(|_| Vec::new());
    scan_row(scan, rows.start - 1, table, &mut scores[0], &mut xs[0]);
    scan_row(scan, rows.start, table, &mut scores[1], &mut xs[1]);
    for y in rows {
        scan_row(scan, y + 1, table, &mut scores[2], &mut xs[2]);
        for &x in &xs[1] {
            if is_maximum(&scores, x) {
                corners.push(Corner {
                    x: x as u32,
                    y: y as u32,
                    score: u32::from(scores[1][x]) - 1,
                });
            }
        }
        scores.rotate_left(1);
        xs.rotate_left(1);
    }
    corners
}

/// The corners of `rows` (all of them, or only the local maxima), computed by the early-exit scalar kernel.
pub(super) fn rows(scan: &Scan<'_>, rows: Range<usize>, suppress: bool) -> Vec<Corner> {
    let table = threshold_table(scan.threshold);
    if suppress {
        maxima(scan, rows, &table)
    } else {
        all(scan, rows, &table)
    }
}
