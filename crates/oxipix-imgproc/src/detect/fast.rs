//! The FAST 9-16 kernel behind [`features`](super::features): scores a row, thins it and lists its corners.
//!
//! For a centre `p` and ring pixels `c_k`, let `d_k` be `p - c_k` (dark ring) or `c_k - p` (bright ring),
//! negative values clamped to zero. The largest value, over both rings and all sixteen arcs of nine, of the
//! smallest `d_k` in the arc is the pixel's *strength*: the pixel is a corner at threshold `t` exactly when
//! the strength exceeds `t`, and OpenCV's score is the strength minus one. A row of strengths (zero where
//! there is no corner) is therefore all the detector, the score and the non-max suppression need.

use super::features::{Corner, RING};
use super::lanes::{Lanes, Wide};
use super::simd::{Ring, RowsFn, avx2_rows};
use crate::rows::map_row_bands;
use std::ops::Range;

/// A picture of at least 7x7 pixels and the threshold.
#[derive(Clone, Copy)]
pub(in crate::detect) struct Scan<'a> {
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

/// Starts of the blocks of `n` positions that cover `0..len` (`len >= n`), each with the part of the block
/// that no earlier block covers, as offsets into the block: the last block overlaps its predecessor.
#[inline(always)]
fn block_parts(len: usize, n: usize) -> impl Iterator<Item = (usize, Range<usize>)> {
    blocks(len, n)
        .enumerate()
        .map(move |(i, at)| (at, i * n - at..(i * n + n).min(len) - at))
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

/// An arc of nine holds one pixel of every opposite pair, so a corner needs a ring value past the threshold
/// in both of the pairs `(k, k + 8)` and `(k + 4, k + 12)`. For the bright ring that is "the smaller of the
/// pairs' larger values is above `p + t`"; for the dark ring "the larger of the pairs' smaller values is below
/// `p - t`". Returns those two values, to be compared once the next compass pairs have been folded in.
#[inline(always)]
fn two_pairs<V: Lanes>(k: usize, load: impl Fn(usize) -> V) -> (V, V) {
    let (a, b, c, d) = (load(k), load(k + 8), load(k + 4), load(k + 12));
    (a.max(b).min(c.max(d)), a.min(b).max(c.min(d)))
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
/// rest of the ring is read; those give `None`, as zeros.
#[inline(always)]
fn block_strength<V: Lanes>(centre: &[u8], ring: &Ring<'_>, at: usize, threshold: V) -> Option<V> {
    let p = V::load(&centre[at..]);
    let (high, low) = (p.add_sat(threshold), p.sub_sat(threshold));
    let load = |k: usize| V::load(ring.block::<V>(k, at));
    // A saturating difference is non-zero exactly where the comparison holds, which is all `any` needs.
    let (bright, dark) = two_pairs(0, load);
    if !bright.sub_sat(high).or(low.sub_sat(dark)).any() {
        return None;
    }
    let (bright_b, dark_b) = two_pairs(2, load);
    let (bright, dark) = (
        bright.min(bright_b).sub_sat(high),
        low.sub_sat(dark.max(dark_b)),
    );
    if !bright.or(dark).any() {
        return None;
    }
    let (bright, dark) = (bright.any(), dark.any());
    let c = sixteen(load);
    let mut strength = V::splat(0);
    if bright {
        strength = arc_strength(&sixteen(|k| c[k].sub_sat(p)));
    }
    if dark {
        strength = strength.max(arc_strength(&sixteen(|k| p.sub_sat(c[k]))));
    }
    Some(strength.and(strength.gt(threshold)))
}

impl Scan<'_> {
    /// Writes the strengths of row `y` to columns `3..width - 3` of `out`, and for each block of them whether
    /// any is non-zero to `active`; `true` when any block is.
    #[inline(always)]
    fn strength_row<V: Lanes>(&self, y: usize, out: &mut [u8], active: &mut [bool]) -> bool {
        let (w, len) = (self.width, self.width - 6);
        let centre = &self.data[y * w + 3..][..len];
        let ring = Ring::new(
            std::array::from_fn(|k| {
                let (dx, dy) = RING[k];
                let start = (y * w + 3).wrapping_add_signed(dy * w as isize + dx);
                &self.data[start..][..len]
            }),
            len,
        );
        let threshold = V::splat(self.threshold);
        let out = &mut out[3..][..len];
        let mut seen = false;
        for (at, on) in blocks(len, V::N).zip(active) {
            let (strength, any) = match block_strength(centre, &ring, at, threshold) {
                Some(strength) => (strength, strength.any()),
                None => (V::splat(0), false),
            };
            seen |= any;
            *on = any;
            strength.store(&mut out[at..]);
        }
        seen
    }

    /// Row `y` of the strengths, or zeros when `y` lies in the 3-pixel frame.
    #[inline(always)]
    fn strength_or_frame<V: Lanes>(&self, y: usize, out: &mut [u8], active: &mut [bool]) -> bool {
        if (3..self.height - 3).contains(&y) {
            self.strength_row::<V>(y, out, active)
        } else {
            out.fill(0);
            active.fill(false);
            false
        }
    }

    /// Every corner of `rows`.
    #[inline(always)]
    fn all<V: Lanes>(&self, rows: Range<usize>) -> Vec<Corner> {
        let len = self.width - 6;
        let mut corners = Vec::new();
        let mut row = vec![0u8; self.width];
        let mut active = vec![false; len.div_ceil(V::N)];
        for y in rows {
            if self.strength_row::<V>(y, &mut row, &mut active) {
                for ((at, part), _) in block_parts(len, V::N).zip(&active).filter(|(_, on)| **on) {
                    let x = 3 + at + part.start;
                    list_row(&row[x..][..part.len()], x, y, &mut corners);
                }
            }
        }
        corners
    }

    /// The corners of `rows` that beat their eight neighbours.
    #[inline(always)]
    fn maxima<V: Lanes>(&self, rows: Range<usize>) -> Vec<Corner> {
        let len = self.width - 6;
        let mut corners = Vec::new();
        let mut window: [Vec<u8>; 3] = std::array::from_fn(|_| vec![0u8; self.width]);
        let mut active: [Vec<bool>; 3] = std::array::from_fn(|_| vec![false; len.div_ceil(V::N)]);
        self.strength_or_frame::<V>(rows.start - 1, &mut window[0], &mut active[0]);
        let mut here = self.strength_or_frame::<V>(rows.start, &mut window[1], &mut active[1]);
        for y in rows {
            let next = self.strength_or_frame::<V>(y + 1, &mut window[2], &mut active[2]);
            if here {
                // Only a block with a strength in its middle row can keep a corner.
                for ((at, part), _) in block_parts(len, V::N)
                    .zip(&active[1])
                    .filter(|(_, on)| **on)
                {
                    let mut kept = [0u8; 64];
                    keep_maxima::<V>(&window, at).store(&mut kept);
                    let x = 3 + at + part.start;
                    list_row(&kept[part], x, y, &mut corners);
                }
            }
            here = next;
            window.rotate_left(1);
            active.rotate_left(1);
        }
        corners
    }
}

/// The strengths of the block at `at` in the middle row of `window` that have a positive score above all eight
/// neighbours', zero elsewhere.
#[inline(always)]
fn keep_maxima<V: Lanes>(window: &[Vec<u8>; 3], at: usize) -> V {
    // Column `at` of the strengths is column `at + 3` of the row, so the neighbours start two before it.
    let [above, row, below] = std::array::from_fn(|k| &window[k][at + 2..]);
    let load = |r: &[u8], dx: usize| V::load(&r[dx..]);
    let around = load(above, 0)
        .max(load(above, 1))
        .max(load(above, 2))
        .max(load(row, 0).max(load(row, 2)))
        .max(load(below, 0).max(load(below, 1)).max(load(below, 2)));
    // Strength 1 is score 0, which never exceeds a neighbour's score.
    let centre = load(row, 1);
    centre.and(centre.gt(around.max(V::splat(1))))
}

/// Appends the corners among the strengths `row`, which start at column `x0` of row `y`, skipping empty
/// stretches eight bytes at a time.
#[inline]
fn list_row(row: &[u8], x0: usize, y: usize, corners: &mut Vec<Corner>) {
    let (words, tail) = row.as_chunks::<8>();
    let mut push = |x: usize, strength: u8| {
        corners.push(Corner {
            x: (x0 + x) as u32,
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

impl<'a> Scan<'a> {
    /// A picture of at least 7x7 pixels.
    pub(in crate::detect) fn new(
        data: &'a [u8],
        (width, height): (usize, usize),
        threshold: u8,
    ) -> Self {
        Self {
            data,
            width,
            height,
            threshold,
        }
    }

    /// The corners of `rows` (all of them, or only the local maxima), computed `V::N` pixels at a time.
    #[inline(always)]
    pub(in crate::detect) fn rows<V: Lanes>(
        &self,
        rows: Range<usize>,
        suppress: bool,
    ) -> Vec<Corner> {
        if suppress {
            self.maxima::<V>(rows)
        } else {
            self.all::<V>(rows)
        }
    }
}

/// [`Scan::rows`] with the lanes `V`.
fn rows_with<V: Lanes>(scan: &Scan<'_>, rows: Range<usize>, suppress: bool) -> Vec<Corner> {
    scan.rows::<V>(rows, suppress)
}

/// Corners in raster order with their OpenCV scores, from the kernel `rows` run on bands of rows.
fn run(scan: &Scan<'_>, suppress: bool, rows: RowsFn) -> Vec<Corner> {
    map_row_bands(3..scan.height - 3, scan.width, |band| {
        rows(scan, band, suppress)
    })
    .concat()
}

/// Whether the target enables hardware 16-byte integer SIMD for [`Wide`].
const HAS_SIMD: bool = cfg!(any(
    target_feature = "sse2",
    target_feature = "simd128",
    all(target_feature = "neon", target_arch = "aarch64")
));

/// Picks the row kernel for a picture with `inner_width` scannable columns (`width - 6`).
///
/// Without hardware SIMD, [`Wide`] falls back to scalar emulation and forces all 16 lanes through
/// the block check when any single lane passes; `[u8; 1]` preserves per-pixel early-out on the
/// compass and diagonal pixels instead.
fn select_rows(inner_width: usize, has_simd: bool) -> RowsFn {
    if !has_simd {
        return rows_with::<[u8; 1]>;
    }
    avx2_rows(inner_width).unwrap_or(if inner_width >= Wide::N {
        rows_with::<Wide>
    } else {
        rows_with::<[u8; 1]>
    })
}

/// [`run`] with the widest vector that fits the picture, or the per-pixel scalar kernel without hardware SIMD.
pub(super) fn detect(
    data: &[u8],
    (width, height): (usize, usize),
    threshold: u8,
    suppress: bool,
) -> Vec<Corner> {
    if width < 7 || height < 7 {
        return Vec::new();
    }
    let scan = Scan::new(data, (width, height), threshold);
    run(&scan, suppress, select_rows(width - 6, HAS_SIMD))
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
        #[values(7, 8, 21, 22, 23, 38, 39, 40, 61, 77)] w: u32,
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
                let scan = Scan::new(image.as_raw(), size, threshold);
                assert_eq!(run(&scan, suppress, rows_with::<[u8; 1]>), want);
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

    #[rstest]
    #[case(1, false, rows_with::<[u8; 1]>)]
    #[case(15, false, rows_with::<[u8; 1]>)]
    #[case(16, false, rows_with::<[u8; 1]>)]
    #[case(64, false, rows_with::<[u8; 1]>)]
    #[case(1, true, rows_with::<[u8; 1]>)]
    #[case(15, true, rows_with::<[u8; 1]>)]
    #[case(16, true, rows_with::<Wide>)]
    #[case(64, true, avx2_rows(64).unwrap_or(rows_with::<Wide>))]
    fn select_rows_picks_expected_kernel(
        #[case] inner_width: usize,
        #[case] has_simd: bool,
        #[case] expected: RowsFn,
    ) {
        assert!(std::ptr::fn_addr_eq(
            select_rows(inner_width, has_simd),
            expected,
        ));
    }

    #[rstest]
    fn scalar_and_wide_kernels_match(
        #[values((22, 7), (31, 13), (64, 25))] dims: (u32, u32),
        #[values(7, 42, 999)] seed: u32,
        #[values(0, 15, 254)] threshold: u8,
        #[values(false, true)] suppress: bool,
    ) {
        let image = noise(dims.0, dims.1, seed);
        let scan = Scan::new(
            image.as_raw(),
            (dims.0 as usize, dims.1 as usize),
            threshold,
        );
        assert_eq!(
            run(&scan, suppress, rows_with::<[u8; 1]>),
            run(&scan, suppress, rows_with::<Wide>)
        );
    }
}
