//! Comparing two frames under a map between them, block by block, by normalised cross-correlation. A block holds
//! several letters, so a wrong map is told from a right one, and its best place is known to a part of a pixel.

use super::features::Frame;
use super::homography::{Mat3, Match, apply, invert, multiply};
use image::GrayImage;
use oxipix_imgproc::warp::warp_perspective;
use std::collections::BTreeMap;

/// Side of a block, and for frames less than `SMALL` pixels wide or high.
const SIDE: usize = 32;
const SMALL_SIDE: usize = 16;
const SMALL: u32 = 400;
/// Blocks compared at most.
const MOST: usize = 200;
/// Correlation from which a block shows the same thing in both frames.
const ALIKE: f32 = 0.7;
/// Least mean squared grey level step, in the direction in which it is weakest, of a block that can be placed: a
/// straight edge looks the same all along itself.
const TEXTURE: f32 = 30.0;
/// Least variance of a block that is not blank.
const BLANK: f32 = 9.0;

/// How well two frames agree under a map.
pub(super) struct Agreement {
    /// The blocks that look alike, at their best place.
    pub(super) alike: Vec<Match>,
    /// Blocks compared.
    pub(super) compared: usize,
}

impl Agreement {
    /// The part of the compared blocks that look alike.
    pub(super) fn share(&self) -> f64 {
        self.alike.len() as f64 / self.compared.max(1) as f64
    }
}

/// Grey levels less their mean.
pub(super) struct Block {
    values: Vec<f32>,
    pub(super) energy: f32,
}

impl Block {
    pub(super) fn new(pixels: &[u8]) -> Self {
        let mean = pixels.iter().map(|p| f32::from(*p)).sum::<f32>() / pixels.len() as f32;
        let values: Vec<f32> = pixels.iter().map(|p| f32::from(*p) - mean).collect();
        let energy = values.iter().map(|v| v * v).sum();
        Self { values, energy }
    }

    /// The mean structure tensor: across, down and mixed.
    fn tensor(&self, side: usize) -> [f32; 3] {
        let (mut xx, mut yy, mut xy) = (0.0, 0.0, 0.0);
        for (row, below) in self
            .values
            .chunks_exact(side)
            .zip(self.values.chunks_exact(side).skip(1))
        {
            for ((pair, here), under) in row.windows(2).zip(row).zip(below) {
                let (gx, gy) = (pair[1] - pair[0], under - here);
                xx += gx * gx;
                yy += gy * gy;
                xy += gx * gy;
            }
        }
        [xx, yy, xy].map(|v| v / self.values.len() as f32)
    }

    /// The smaller eigenvalue of the structure tensor.
    pub(super) fn texture(&self, side: usize) -> f32 {
        let [xx, yy, xy] = self.tensor(side);
        (xx + yy) / 2.0 - ((xx - yy) / 2.0).hypot(xy)
    }

    /// How much neighbouring pixels deviate from the mean together, and how much each on its own: the parts of the
    /// variance, without a change of light all over the block. Print is wider than a pixel of the photo, so its
    /// neighbours deviate together; after a reduction it may not be. The noise of a sensor is each pixel's own,
    /// however strong it is.
    pub(super) fn deviation(&self, side: usize) -> (f32, f32) {
        let (n, middle) = (self.values.len() as f32, (side - 1) as f32 / 2.0);
        let (mut across, mut down) = (0.0, 0.0);
        for (y, row) in self.values.chunks_exact(side).enumerate() {
            down += (y as f32 - middle) * row.iter().sum::<f32>();
            for (x, v) in row.iter().enumerate() {
                across += (x as f32 - middle) * v;
            }
        }
        let light = (across.powi(2) + down.powi(2)) * 12.0 / (n * (n - 1.0));
        // The mean squared step of neighbours is twice what they deviate on their own, here in two directions.
        let [xx, yy, _] = self.tensor(side);
        let alone = (xx + yy) / 4.0 * n / ((side - 1) * (side - 1)) as f32;
        ((self.energy - light) / n - alone, alone)
    }

    /// The correlation with a window of the same size, given row by row.
    pub(super) fn correlation<'a>(
        &self,
        side: usize,
        window: impl Iterator<Item = &'a [u8]>,
    ) -> f32 {
        let (mut dot, mut sum, mut squares) = (0.0f32, 0u32, 0u32);
        for (row, own) in window.zip(self.values.chunks_exact(side)) {
            let mut lanes = [0f32; 8];
            for (pixels, values) in row.as_chunks::<8>().0.iter().zip(own.as_chunks::<8>().0) {
                for ((lane, p), v) in lanes.iter_mut().zip(pixels).zip(values) {
                    *lane += f32::from(*p) * v;
                }
            }
            dot += lanes.iter().sum::<f32>();
            sum += row.iter().map(|p| u32::from(*p)).sum::<u32>();
            squares += row.iter().map(|p| u32::from(*p).pow(2)).sum::<u32>();
        }
        let energy = squares as f32 - (sum as f32).powi(2) / self.values.len() as f32;
        dot / (energy.max(1.0) * self.energy).sqrt()
    }
}

/// Where the vertex of the parabola through three neighbouring scores is, from the middle one.
fn vertex([before, top, after]: [f32; 3]) -> f64 {
    let bend = before + after - 2.0 * top;
    if bend < 0.0 {
        f64::from((before - after) / (2.0 * bend))
    } else {
        0.0
    }
}

impl Frame {
    /// The deviation, see [`Block::deviation`], of the pixels that were taken of a square of `picture`: `side` pixels
    /// wide, around `middle`. Reducing or turning a frame makes neighbours share their noise. A square beyond the
    /// border is moved inside.
    pub(super) fn deviation_as_taken(&self, middle: (f64, f64), side: usize) -> (f32, f32) {
        let (w, h) = self.taken.dimensions();
        let side = ((side as f64 * self.shrink).round() as usize).min(w.min(h) as usize);
        let corner = |middle: f64, end: u32| {
            let corner = (middle * self.shrink - side as f64 / 2.0).round();
            (corner.max(0.0) as usize).min(end as usize - side)
        };
        let rows = window(&self.taken, side, corner(middle.0, w), corner(middle.1, h));
        let pixels: Vec<u8> = rows.flatten().copied().collect();
        Block::new(&pixels).deviation(side)
    }
}

/// Two frames and a supposed map from the later to the earlier one.
pub(super) struct Comparison<'a> {
    pub(super) earlier: &'a Frame,
    pub(super) later: &'a Frame,
    pub(super) back: Mat3,
    pub(super) side: usize,
}

/// Whether `p` is in a picture of this size, `margin` pixels from its border.
pub(super) fn inside(p: (f64, f64), (w, h): (u32, u32), margin: f64) -> bool {
    (margin..f64::from(w) - margin).contains(&p.0) && (margin..f64::from(h) - margin).contains(&p.1)
}

/// The rows of the square of `side` pixels whose top left corner is `(left, top)`.
pub(super) fn window(
    picture: &GrayImage,
    side: usize,
    left: usize,
    top: usize,
) -> impl Iterator<Item = &[u8]> {
    let width = picture.width() as usize;
    (top..top + side).map(move |y| &picture.as_raw()[y * width + left..][..side])
}

impl<'a> Comparison<'a> {
    /// `None` for a singular map.
    pub(super) fn new(earlier: &'a Frame, later: &'a Frame, map: &Mat3) -> Option<Self> {
        let small = |f: &Frame| f.picture.width().min(f.picture.height()) < SMALL;
        let side = if small(earlier) || small(later) {
            SMALL_SIDE
        } else {
            SIDE
        };
        Some(Self {
            earlier,
            later,
            back: invert(map)?,
            side,
        })
    }

    /// The same comparison in small blocks, in which a single character counts.
    pub(super) fn fine(self) -> Self {
        Self {
            side: SMALL_SIDE,
            ..self
        }
    }

    /// Corners of the earlier frame that the later one shows too, half a block apart or more: at most `MOST`, taken
    /// evenly from all of the shared part.
    fn places(&self, reach: usize) -> Vec<(usize, usize)> {
        let half = self.side / 2;
        let margin = half as f64;
        let mut cells = BTreeMap::new();
        for p in &self.earlier.points {
            let p = (p.0.round(), p.1.round());
            let shown = inside(p, self.earlier.picture.dimensions(), margin + reach as f64)
                && inside(
                    apply(&self.back, p),
                    self.later.picture.dimensions(),
                    margin,
                );
            if shown {
                let (x, y) = (p.0 as usize, p.1 as usize);
                cells.entry((y / half, x / half)).or_insert((x, y));
            }
        }
        let step = cells.len().div_ceil(MOST).max(1);
        cells.into_values().step_by(step).collect()
    }

    /// The later frame's view of the block of the earlier one whose top left corner is `(left, top)`.
    pub(super) fn seen_later(&self, left: usize, top: usize) -> Block {
        let shift = [1.0, 0.0, left as f64, 0.0, 1.0, top as f64, 0.0, 0.0, 1.0];
        let map = multiply(&self.back, &shift).map(|v| v as f32);
        let side = self.side as u32;
        Block::new(warp_perspective(&self.later.picture, &map, (side, side)).as_raw())
    }

    /// The rows of the earlier frame's window whose top left corner is `(left, top)`.
    pub(super) fn window(&self, left: usize, top: usize) -> impl Iterator<Item = &'a [u8]> {
        window(&self.earlier.picture, self.side, left, top)
    }

    /// Looks for the block at `(x, y)` up to `reach` pixels around it: its best place if it looks alike there,
    /// and `None` when the block has too little texture to tell.
    fn locate(&self, (x, y): (usize, usize), reach: usize) -> Option<Option<(f64, f64)>> {
        let (left, top) = (x - self.side / 2, y - self.side / 2);
        let own: Vec<u8> = self.window(left, top).flatten().copied().collect();
        if Block::new(&own).texture(self.side) < TEXTURE {
            return None;
        }
        let block = self.seen_later(left, top);
        if block.energy < BLANK * own.len() as f32 {
            return Some(None);
        }
        let n = 2 * reach + 1;
        let scores: Vec<f32> = (0..n * n)
            .map(|i| self.window(left + i % n - reach, top + i / n - reach))
            .map(|window| block.correlation(self.side, window))
            .collect();
        let best = (0..n * n).max_by(|a, b| scores[*a].total_cmp(&scores[*b]))?;
        let (dx, dy) = (best % n, best / n);
        let peak = (1..n - 1).contains(&dx) && (1..n - 1).contains(&dy) && scores[best] >= ALIKE;
        Some(peak.then(|| {
            let around =
                |step: usize| vertex([scores[best - step], scores[best], scores[best + step]]);
            (
                x as f64 + dx as f64 - reach as f64 + around(1),
                y as f64 + dy as f64 - reach as f64 + around(n),
            )
        }))
    }

    /// Compares the frames wherever both show texture, allowing each block to be `reach` pixels off.
    pub(super) fn run(&self, reach: usize) -> Agreement {
        let reach = reach.min(self.side / 4);
        let mut result = Agreement {
            alike: Vec::new(),
            compared: 0,
        };
        for (x, y) in self.places(reach) {
            let Some(found) = self.locate((x, y), reach) else {
                continue;
            };
            result.compared += 1;
            let from = apply(&self.back, (x as f64, y as f64));
            result.alike.extend(found.map(|to| (from, to)));
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::super::blotches::Blotches;
    use super::super::homography::IDENTITY;
    use super::*;

    #[test]
    fn the_vertex_leans_to_the_higher_neighbour_and_stays_on_a_flat_top() {
        assert_eq!(vertex([0.5, 1.0, 0.5]), 0.0);
        assert!((vertex([0.5, 1.0, 0.75]) - 1.0 / 6.0).abs() < 1e-6);
        assert_eq!(vertex([1.0, 1.0, 1.0]), 0.0);
    }

    #[test]
    fn a_straight_edge_and_blank_paper_have_no_texture_but_a_corner_has() {
        let block = |ink: fn(usize, usize) -> bool| {
            let pixels: Vec<u8> = (0..256)
                .map(|i| if ink(i % 16, i / 16) { 40 } else { 235 })
                .collect();
            Block::new(&pixels).texture(16)
        };
        assert_eq!(block(|_, _| false), 0.0);
        assert!(block(|x, _| x < 8) < TEXTURE);
        assert!(block(|x, y| x < 8 && y < 8) > TEXTURE);
    }

    #[test]
    fn blank_blocks_are_skipped_and_a_blank_view_counts_against_the_map() {
        let frame = |ink: bool, points: &[(f64, f64)]| Frame {
            taken: GrayImage::new(64, 64),
            picture: GrayImage::from_fn(64, 64, |x, y| {
                let dark = ink && (24..40).contains(&x) && (24..40).contains(&y);
                image::Luma([if dark { 40 } else { 235 }])
            }),
            shrink: 1.0,
            noise: 0.0,
            blotches: Blotches::new(&GrayImage::new(64, 64)),
            points: points.to_vec(),
            descriptors: Vec::new(),
        };
        let square = frame(true, &[(14.0, 14.0), (40.0, 40.0)]);
        let compare = |later: &Frame| {
            let found = Comparison::new(&square, later, &IDENTITY).unwrap().run(4);
            (found.alike.len(), found.compared)
        };
        assert_eq!(compare(&square), (1, 1));
        assert_eq!(compare(&frame(false, &[])), (0, 1));
    }

    /// `shrink` pixels of the frame make one of the picture.
    #[test]
    fn a_square_is_read_as_it_was_taken_and_never_beyond_the_border() {
        let frame = |shrink: f64| Frame {
            // Stripes of one pixel deviate on their own, all others not at all.
            taken: GrayImage::from_fn(100, 60, |x, _| {
                image::Luma([if x < 50 { (x % 2) as u8 * 200 } else { 0 }])
            }),
            picture: GrayImage::new(50, 30),
            shrink,
            noise: 0.0,
            blotches: Blotches::new(&GrayImage::new(50, 30)),
            points: Vec::new(),
            descriptors: Vec::new(),
        };
        let striped = |shrink, middle| frame(shrink).deviation_as_taken(middle, 16).1 > 1000.0;
        assert!(striped(2.0, (8.0, 15.0)) && !striped(2.0, (42.0, 15.0)));
        assert!(striped(1.0, (30.0, 30.0)) && !striped(1.0, (70.0, 30.0)));
        assert!(striped(2.0, (-1e9, -40.0)) && !striped(2.0, (1e300, 1e300)));
        assert!(striped(2.0, (8.0, 29.0)) && !striped(2.0, (49.0, 15.0)));
        // More than the frame has.
        assert!(striped(9.0, (0.0, 0.0)));
    }
}
