//! Several frames on one canvas. The canvas is cut into tiles that the same frames cover: a tile of one frame is
//! copied, and only where frames overlap are they weighted.

use super::blend::{Layer, average, blend, copy_opaque};
use crate::simd::canvas::{Strip, paint};
use image::RgbaImage;
use std::ops::Range;

/// A frame placed on the canvas.
struct Placed<'a> {
    raw: &'a [u8],
    /// Canvas columns and rows of the frame.
    columns: Range<usize>,
    rows: Range<usize>,
    /// The weight of each column by its distance to the nearer vertical edge, once for every byte of a pixel.
    weights: Vec<f32>,
}

/// Weight of the line `at` of `extent` lines: its distance to the nearer edge, 1 from `blend` pixels in.
fn weight(at: usize, extent: usize, blend: u32) -> f32 {
    let edge = (at + 1).min(extent - at) as u32;
    edge.min(blend) as f32 / blend as f32
}

impl<'a> Placed<'a> {
    fn new(img: &'a RgbaImage, (left, top): (usize, usize), blend: u32) -> Self {
        let (width, height) = (img.width() as usize, img.height() as usize);
        Self {
            raw: img.as_raw(),
            columns: left..left + width,
            rows: top..top + height,
            weights: (0..width)
                .flat_map(|x| [weight(x, width, blend); 4])
                .collect(),
        }
    }

    /// The pixels in the given columns of canvas row `y`.
    fn pixels(&self, y: usize, columns: &Range<usize>) -> &'a [u8] {
        let start = (y - self.rows.start) * self.columns.len() + columns.start - self.columns.start;
        &self.raw[start * 4..][..columns.len() * 4]
    }

    /// The weight of canvas row `y` by its distance to the nearer horizontal edge.
    fn row_weight(&self, y: usize, blend: u32) -> f32 {
        weight(y - self.rows.start, self.rows.len(), blend)
    }

    /// The pixels and weights in the given columns of canvas row `y`.
    fn layer(&self, y: usize, columns: &Range<usize>, blend: u32) -> Layer<'_> {
        Layer {
            pixels: self.pixels(y, columns),
            weights: &self.weights[(columns.start - self.columns.start) * 4..][..columns.len() * 4],
            limit: self.row_weight(y, blend),
        }
    }

    /// The canvas columns whose weight is 1.
    fn full(&self, blend: u32) -> Range<usize> {
        let margin = blend.saturating_sub(1) as usize;
        let columns = &self.columns;
        columns.start.saturating_add(margin)..columns.end.saturating_sub(margin)
    }
}

/// Columns of the canvas and the frames that cover all of them, in the order they were given.
struct Tile<'a> {
    columns: Range<usize>,
    frames: Vec<&'a Placed<'a>>,
    /// The columns of a tile of two frames where both have the weight 1 if their rows have it too.
    even: Range<usize>,
}

impl<'a> Tile<'a> {
    fn new(columns: Range<usize>, frames: Vec<&'a Placed<'a>>, blend_width: u32) -> Self {
        let mut even = columns.clone();
        for full in frames.iter().map(|frame| frame.full(blend_width)) {
            even = even.start.max(full.start)..even.end.min(full.end);
        }
        if frames.len() != 2 || even.is_empty() {
            even = columns.end..columns.end;
        }
        Self {
            columns,
            frames,
            even,
        }
    }

    /// Writes the pixels of canvas row `y`. `white` is a white row of the canvas.
    fn paint(&self, strip: &mut Strip, y: usize, blend_width: u32, white: &[u8]) {
        match self.frames.as_slice() {
            [] => strip.copy(&white[..self.columns.len() * 4]),
            [frame] => copy_opaque(strip, frame.pixels(y, &self.columns)),
            // Without a blend the last frame hides the others.
            [.., frame] if blend_width == 0 => copy_opaque(strip, frame.pixels(y, &self.columns)),
            [a, b, ..] => {
                let Range { start, end } = self.columns;
                if a.row_weight(y, blend_width) < 1.0 || b.row_weight(y, blend_width) < 1.0 {
                    self.blend(strip, y, start..end, blend_width);
                    return;
                }
                self.blend(strip, y, start..self.even.start, blend_width);
                average(strip, a.pixels(y, &self.even), b.pixels(y, &self.even));
                self.blend(strip, y, self.even.end..end, blend_width);
            }
        }
    }

    /// Writes the weighted mean of the frames in some of the columns.
    fn blend(&self, strip: &mut Strip, y: usize, columns: Range<usize>, blend_width: u32) {
        let layer = |frame: &&'a Placed<'a>| frame.layer(y, &columns, blend_width);
        let layers: Vec<Layer> = self.frames.iter().map(layer).collect();
        blend(strip, columns.len() * 4, &layers);
    }
}

/// The ranges between neighbours of `ends`.
fn between(ends: impl Iterator<Item = usize>) -> Vec<Range<usize>> {
    let mut ends: Vec<usize> = ends.collect();
    ends.sort_unstable();
    ends.dedup();
    ends.windows(2).map(|pair| pair[0]..pair[1]).collect()
}

/// Rows of the canvas and the tiles that each of them consists of, from left to right.
struct Shelf<'a> {
    rows: Range<usize>,
    tiles: Vec<Tile<'a>>,
}

impl<'a> Shelf<'a> {
    fn new(rows: Range<usize>, frames: &'a [Placed<'a>], width: usize, blend_width: u32) -> Self {
        let covers = |all: &Range<usize>, part: &Range<usize>| {
            all.start <= part.start && part.end <= all.end
        };
        let here: Vec<&Placed> = (frames.iter())
            .filter(|frame| covers(&frame.rows, &rows))
            .collect();
        let ends = here.iter().flat_map(|f| [f.columns.start, f.columns.end]);
        let tile = |columns: Range<usize>| {
            let frames = here.iter().filter(|f| covers(&f.columns, &columns));
            let frames = frames.copied().collect();
            Tile::new(columns, frames, blend_width)
        };
        let tiles = between(ends.chain([0, width]))
            .into_iter()
            .map(tile)
            .collect();
        Self { rows, tiles }
    }
}

/// The frames, none of them empty, on a canvas of `size` that they touch on every side. Each comes with the canvas
/// column and row of its first pixel.
pub(super) fn stitch(
    frames: &[(&RgbaImage, usize, usize)],
    size: (u32, u32),
    blend_width: u32,
) -> RgbaImage {
    let width = size.0 as usize;
    let placed: Vec<Placed> = (frames.iter())
        .map(|(img, left, top)| Placed::new(img, (*left, *top), blend_width))
        .collect();
    let ends = placed.iter().flat_map(|f| [f.rows.start, f.rows.end]);
    let shelves: Vec<Shelf> = (between(ends).into_iter())
        .map(|rows| Shelf::new(rows, &placed, width, blend_width))
        .collect();
    let white = vec![255; width * 4];
    paint(size, |rows, strip| {
        for shelf in &shelves {
            for y in rows.start.max(shelf.rows.start)..rows.end.min(shelf.rows.end) {
                for tile in &shelf.tiles {
                    tile.paint(strip, y, blend_width, &white);
                }
            }
        }
    })
}
