//! The FAST 9-16 kernel behind [`features`](super::features): scores a row, thins it and lists its corners.
//!
//! For a centre `p` and ring pixels `c_k`, let `d_k` be `p - c_k` (dark ring) or `c_k - p` (bright ring),
//! negative values clamped to zero. The largest value, over both rings and all sixteen arcs of nine, of the
//! smallest `d_k` in the arc is the pixel's *strength*: the pixel is a corner at threshold `t` exactly when
//! the strength exceeds `t`, and OpenCV's score is the strength minus one. A row of strengths (zero where
//! there is no corner) is therefore all the detector, the score and the non-max suppression need.

use super::features::{Corner, RING};
use super::lanes::{Lanes, Wide};
use crate::rows::map_row_bands;
use std::ops::Range;

/// A picture of at least 7x7 pixels and the threshold.
#[derive(Clone, Copy)]
struct Scan<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    threshold: u8,
}

/// Starts of the blocks of `n` positions that cover `0..len` (`len >= n`); the last one may overlap.
///
/// An iterator rather than a callback, so that the loop body stays inside the loop: a closure that large is
/// not inlined and costs a function call per block.
#[inline(always)]
fn blocks(len: usize, n: usize) -> impl Iterator<Item = usize> {
    (0..len.div_ceil(n)).map(move |i| (i * n).min(len - n))
}

/// Largest, over the sixteen arcs of nine, of the smallest value in the arc.
///
/// The arcs starting at `k - 1` and `k` (`k` odd) share the eight values from `k`, so eight runs of eight
/// cover all sixteen.
#[inline(always)]
fn arc_strength<V: Lanes>(d: &[V; 16]) -> V {
    let two: [V; 8] = std::array::from_fn(|i| d[2 * i + 1].min(d[(2 * i + 2) % 16]));
    let four: [V; 8] = std::array::from_fn(|i| two[i].min(two[(i + 1) % 8]));
    let mut best = V::splat(0);
    for i in 0..8 {
        let eight = four[i].min(four[(i + 2) % 8]);
        let ends = d[2 * i].max(d[(2 * i + 9) % 16]);
        best = best.max(eight.min(ends));
    }
    best
}

/// An arc of nine holds one pixel of every opposite pair. `true` for the lanes that have a hit in both of the
/// pairs `(k, k + 8)` and `(k + 4, k + 12)`.
#[inline(always)]
fn two_pairs<V: Lanes>(k: usize, hit: impl Fn(usize) -> V) -> V {
    hit(k).or(hit(k + 8)).and(hit(k + 4).or(hit(k + 12)))
}

/// `f(0..16)` as an array. `std::array::from_fn` is left out of line here, which costs a call per block.
#[inline(always)]
fn sixteen<V: Lanes>(f: impl Fn(usize) -> V) -> [V; 16] {
    let mut out = [V::splat(0); 16];
    for (k, v) in out.iter_mut().enumerate() {
        *v = f(k);
    }
    out
}

/// Strengths of the `V::N` pixels starting `at` positions into the ring rows; zero where not a corner.
///
/// Most blocks of a real picture are rejected on the compass pixels, or on those and the diagonals, before the
/// rest of the ring is read.
#[inline(always)]
fn block_strength<V: Lanes>(centre: &[u8], ring: &[&[u8]; 16], at: usize, threshold: V) -> V {
    let p = V::load(&centre[at..]);
    let (high, low) = (p.add_sat(threshold), p.sub_sat(threshold));
    let load = |k: usize| V::load(&ring[k][at..]);
    let bright_at = |k: usize| load(k).gt(high);
    let dark_at = |k: usize| low.gt(load(k));
    let none = V::splat(0);
    let (mut bright, mut dark) = (two_pairs(0, bright_at), two_pairs(0, dark_at));
    if !bright.or(dark).any() {
        return none;
    }
    bright = bright.and(two_pairs(2, bright_at));
    dark = dark.and(two_pairs(2, dark_at));
    if !bright.or(dark).any() {
        return none;
    }
    let c = sixteen(load);
    let mut strength = none;
    if bright.any() {
        strength = arc_strength(&sixteen(|k| c[k].sub_sat(p)));
    }
    if dark.any() {
        strength = strength.max(arc_strength(&sixteen(|k| p.sub_sat(c[k]))));
    }
    strength.and(strength.gt(threshold))
}

impl Scan<'_> {
    /// Writes the strengths of row `y` to columns `3..width - 3` of `out`; `true` when any is non-zero.
    #[inline(always)]
    fn strength_row<V: Lanes>(&self, y: usize, out: &mut [u8]) -> bool {
        let (w, len) = (self.width, self.width - 6);
        let centre = &self.data[y * w + 3..][..len];
        let ring: [&[u8]; 16] = std::array::from_fn(|k| {
            let (dx, dy) = RING[k];
            let start = (y * w + 3).wrapping_add_signed(dy * w as isize + dx);
            &self.data[start..][..len]
        });
        let threshold = V::splat(self.threshold);
        let out = &mut out[3..][..len];
        let mut seen = V::splat(0);
        for at in blocks(len, V::N) {
            let strength = block_strength(centre, &ring, at, threshold);
            seen = seen.or(strength);
            strength.store(&mut out[at..]);
        }
        seen.any()
    }

    /// Row `y` of the strengths, or zeros when `y` lies in the 3-pixel frame.
    #[inline(always)]
    fn strength_or_frame<V: Lanes>(&self, y: usize, out: &mut [u8]) -> bool {
        if (3..self.height - 3).contains(&y) {
            self.strength_row::<V>(y, out)
        } else {
            out.fill(0);
            false
        }
    }

    /// Every corner of `rows`.
    fn all<V: Lanes>(&self, rows: Range<usize>) -> Vec<Corner> {
        let mut corners = Vec::new();
        let mut row = vec![0u8; self.width];
        for y in rows {
            if self.strength_row::<V>(y, &mut row) {
                list_row(&row, y, &mut corners);
            }
        }
        corners
    }

    /// The corners of `rows` that beat their eight neighbours.
    fn maxima<V: Lanes>(&self, rows: Range<usize>) -> Vec<Corner> {
        let mut corners = Vec::new();
        let mut window: [Vec<u8>; 3] = std::array::from_fn(|_| vec![0u8; self.width]);
        let mut kept = vec![0u8; self.width];
        self.strength_or_frame::<V>(rows.start - 1, &mut window[0]);
        let mut here = self.strength_or_frame::<V>(rows.start, &mut window[1]);
        for y in rows {
            let next = self.strength_or_frame::<V>(y + 1, &mut window[2]);
            if here {
                suppress_row::<V>(&window, &mut kept);
                list_row(&kept, y, &mut corners);
            }
            here = next;
            window.rotate_left(1);
        }
        corners
    }
}

/// Keeps in `out` the strengths of the middle row that have a positive score above all eight neighbours'.
#[inline(always)]
fn suppress_row<V: Lanes>(window: &[Vec<u8>; 3], out: &mut [u8]) {
    let len = out.len() - 6;
    let [above, row, below] = std::array::from_fn(|k| &window[k][2..][..len + 2]);
    let out = &mut out[3..][..len];
    for at in blocks(len, V::N) {
        let load = |r: &[u8], dx: usize| V::load(&r[at + dx..]);
        let around = load(above, 0)
            .max(load(above, 1))
            .max(load(above, 2))
            .max(load(row, 0).max(load(row, 2)))
            .max(load(below, 0).max(load(below, 1)).max(load(below, 2)));
        // Strength 1 is score 0, which never exceeds a neighbour's score.
        let centre = load(row, 1);
        centre
            .and(centre.gt(around.max(V::splat(1))))
            .store(&mut out[at..]);
    }
}

/// Appends the corners of a row of strengths, skipping empty stretches eight bytes at a time.
#[inline]
fn list_row(row: &[u8], y: usize, corners: &mut Vec<Corner>) {
    let (words, tail) = row.as_chunks::<8>();
    let mut push = |x: usize, strength: u8| {
        corners.push(Corner {
            x: x as u32,
            y: y as u32,
            score: u32::from(strength) - 1,
        });
    };
    for (i, word) in words.iter().enumerate() {
        let mut bits = u64::from_le_bytes(*word);
        while bits != 0 {
            let lane = bits.trailing_zeros() as usize / 8;
            push(i * 8 + lane, word[lane]);
            bits &= !(0xFF << (lane * 8));
        }
    }
    for (i, &strength) in tail.iter().enumerate().filter(|(_, s)| **s != 0) {
        push(words.len() * 8 + i, strength);
    }
}

/// Corners in raster order with their OpenCV scores, computed `V::N` pixels at a time.
fn run<V: Lanes>(scan: &Scan<'_>, suppress: bool) -> Vec<Corner> {
    let rows = 3..scan.height - 3;
    let bands = map_row_bands(rows, scan.width, |rows| {
        if suppress {
            scan.maxima::<V>(rows)
        } else {
            scan.all::<V>(rows)
        }
    });
    bands.concat()
}

/// [`run`] with the widest vector that fits the picture.
pub(super) fn detect(
    data: &[u8],
    (width, height): (usize, usize),
    threshold: u8,
    suppress: bool,
) -> Vec<Corner> {
    if width < 7 || height < 7 {
        return Vec::new();
    }
    let scan = Scan {
        data,
        width,
        height,
        threshold,
    };
    if width - 6 >= Wide::N {
        run::<Wide>(&scan, suppress)
    } else {
        run::<[u8; 1]>(&scan, suppress)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use image::GrayImage;
    use rstest::rstest;

    /// The corners as defined, one pixel and one arc at a time.
    fn reference(image: &GrayImage, threshold: u8, suppress: bool) -> Vec<Corner> {
        let (w, h) = (image.width() as i32, image.height() as i32);
        let at = |x: i32, y: i32| i32::from(image.get_pixel(x as u32, y as u32).0[0]);
        let score = |x: i32, y: i32| -> Option<i32> {
            if !(3..w - 3).contains(&x) || !(3..h - 3).contains(&y) {
                return None;
            }
            let d = RING.map(|(dx, dy)| at(x, y) - at(x + dx as i32, y + dy as i32));
            let arcs = (0..16).flat_map(|k| {
                let arc: [i32; 9] = std::array::from_fn(|i| d[(k + i) % 16]);
                [arc.into_iter().min(), arc.map(|v| -v).into_iter().min()]
            });
            let best = arcs.flatten().max()?;
            (best > i32::from(threshold)).then_some(best - 1)
        };
        let kept = |x: i32, y: i32, s: i32| {
            let around = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)));
            !suppress
                || around
                    .filter(|&n| n != (x, y))
                    .all(|(nx, ny)| s > score(nx, ny).unwrap_or(0))
        };
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .filter_map(|(x, y)| {
                score(x, y).filter(|&s| kept(x, y, s)).map(|s| Corner {
                    x: x as u32,
                    y: y as u32,
                    score: s as u32,
                })
            })
            .collect()
    }

    /// Noise as it is, squashed into a few close levels (ties, low thresholds) or into black and white.
    fn picture(w: u32, h: u32, kind: u32) -> GrayImage {
        let mut image = noise(w, h, w * 131 + h + kind);
        image.iter_mut().for_each(|v| match kind {
            1 => *v = 100 + *v % 5,
            2 => *v = if *v < 128 { 0 } else { 255 },
            _ => {}
        });
        image
    }

    #[rstest]
    fn vector_and_scalar_kernels_match_the_definition(
        #[values(7, 8, 21, 22, 23, 38, 61)] w: u32,
        #[values(6, 7, 8, 33)] h: u32,
        #[values(0, 1, 20, 254, 255)] threshold: u8,
        #[values(0, 1, 2)] kind: u32,
    ) {
        let image = picture(w, h, kind);
        let size = (w as usize, h as usize);
        for suppress in [false, true] {
            let want = reference(&image, threshold, suppress);
            assert_eq!(detect(image.as_raw(), size, threshold, suppress), want);
            if size.1 >= 7 {
                let scan = Scan {
                    data: image.as_raw(),
                    width: size.0,
                    height: size.1,
                    threshold,
                };
                assert_eq!(run::<[u8; 1]>(&scan, suppress), want);
            }
        }
    }

    #[rstest]
    fn forced_parallel_equals_forced_sequential(
        #[values(false, true)] suppress: bool,
        #[values((97, 61), (30, 200), (19, 7))] size: (u32, u32),
    ) {
        let image = picture(size.0, size.1, 0);
        let size = (size.0 as usize, size.1 as usize);
        let run = |min| with_min_elements(min, || detect(image.as_raw(), size, 10, suppress));
        assert_eq!(run(usize::MAX), run(0));
    }
}
