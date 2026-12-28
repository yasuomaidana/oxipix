//! Several frames on one canvas. The canvas is cut into tiles that the same frames cover: a tile of one frame is
//! copied, and only where frames overlap are they weighted. Where the tiles would be many and small, the frames are added
//! up row by row instead.

use super::blend::{Layer, Sum, accumulate, average, blend, copy_opaque, write_means};
use crate::simd::canvas::{Strip, paint};
use image::RgbaImage;
use std::collections::BTreeMap;
use std::ops::Range;

/// A frame placed on the canvas.
struct Placed<'a> {
    raw: &'a [u8],
    /// Canvas columns and rows of the frame.
    columns: Range<usize>,
    rows: Range<usize>,
    /// See [`column_weights`].
    weights: &'a [f32],
}

/// Weight of the line `at` of `extent` lines: its distance to the nearer edge, 1 from `blend` pixels in.
fn weight(at: usize, extent: usize, blend: u32) -> f32 {
    if blend == 0 {
        return 1.0;
    }
    let edge = (at + 1).min(extent - at) as u32;
    edge.min(blend) as f32 / blend as f32
}

/// The weight of each column of a frame by its distance to the nearer vertical edge, once for every byte of a pixel.
fn column_weights(width: usize, blend: u32) -> Vec<f32> {
    (0..width)
        .flat_map(|x| [weight(x, width, blend); 4])
        .collect()
}

impl<'a> Placed<'a> {
    fn new(img: &'a RgbaImage, (left, top): (usize, usize), weights: &'a [f32]) -> Self {
        let (width, height) = (img.width() as usize, img.height() as usize);
        Self {
            raw: img.as_raw(),
            columns: left..left + width,
            rows: top..top + height,
            weights,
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

/// Pixels that a tile is computed in at once, so a narrower one costs as much.
const BLOCK_PIXELS: usize = 16;
/// How many times less than a whole row of each frame the tiles must cost at least. Measured with 6 to 50 frames.
const TILE_GAIN: usize = 4;

/// How the rows between two neighbouring frame edges are painted.
enum Shelf<'a> {
    /// The tiles that each of the rows consists of, from left to right.
    Tiles(Vec<Tile<'a>>),
    /// The frames on the rows, to be added up one after the other.
    Sums(Vec<&'a Placed<'a>>),
}

impl<'a> Shelf<'a> {
    /// The shelf for `rows`, in which no frame begins or ends.
    ///
    /// Every tile lists its frames, so the work for tiles grows with the square of the number of frames, while adding
    /// up the frames takes one step per pixel of each. Tiles are used only where whatever they add to that is a small
    /// part of it.
    fn new(rows: &Range<usize>, frames: &'a [Placed<'a>], width: usize, blend_width: u32) -> Self {
        let here: Vec<&Placed> = (frames.iter())
            .filter(|frame| covers(&frame.rows, rows))
            .collect();
        let ends = here.iter().flat_map(|f| [f.columns.start, f.columns.end]);
        let columns = between(ends.chain([0, width]));
        let pixels: usize = here.iter().map(|frame| frame.columns.len()).sum();
        if columns.len() * here.len() * BLOCK_PIXELS * TILE_GAIN > pixels {
            return Self::Sums(here);
        }
        let tile = |columns: Range<usize>| {
            let frames = here.iter().filter(|f| covers(&f.columns, &columns));
            let frames = frames.copied().collect();
            Tile::new(columns, frames, blend_width)
        };
        Self::Tiles(columns.into_iter().map(tile).collect())
    }

    /// Writes canvas row `y`. `sums` is scratch memory, whatever it holds.
    fn paint(
        &self,
        strip: &mut Strip,
        y: usize,
        blend_width: u32,
        white: &[u8],
        sums: &mut Vec<Sum>,
    ) {
        match self {
            Self::Tiles(tiles) => {
                for tile in tiles {
                    tile.paint(strip, y, blend_width, white);
                }
            }
            Self::Sums(frames) => {
                sums.clear();
                sums.resize(white.len() / 4, [0.0; 4]);
                for frame in frames {
                    let sums = &mut sums[frame.columns.clone()];
                    if blend_width == 0 {
                        // The frame hides those before it.
                        sums.fill([0.0; 4]);
                    }
                    accumulate(sums, &frame.layer(y, &frame.columns, blend_width));
                }
                write_means(strip, sums);
            }
        }
    }
}

/// Whether `part` lies inside `all`.
fn covers(all: &Range<usize>, part: &Range<usize>) -> bool {
    all.start <= part.start && part.end <= all.end
}

/// The frames, none of them empty, on a canvas of `size` that they touch on every side. Each comes with the canvas
/// column and row of its first pixel.
pub(super) fn stitch(
    frames: &[(&RgbaImage, usize, usize)],
    size: (u32, u32),
    blend_width: u32,
) -> RgbaImage {
    let width = size.0 as usize;
    // Frames of one width share their weights.
    let mut weights = BTreeMap::new();
    for (img, ..) in frames {
        let width = img.width() as usize;
        weights
            .entry(width)
            .or_insert_with(|| column_weights(width, blend_width));
    }
    let placed: Vec<Placed> = (frames.iter())
        .map(|(img, left, top)| Placed::new(img, (*left, *top), &weights[&(img.width() as usize)]))
        .collect();
    let shelves = between(placed.iter().flat_map(|f| [f.rows.start, f.rows.end]));
    let white = vec![255; width * 4];
    paint(size, |band, strip| {
        let mut sums = Vec::new();
        // A shelf lives only while it is painted: all of them together would list every frame many times.
        let in_band = |rows: &Range<usize>| rows.start.max(band.start)..rows.end.min(band.end);
        for rows in shelves.iter().map(in_band).filter(|rows| !rows.is_empty()) {
            let shelf = Shelf::new(&rows, &placed, width, blend_width);
            for y in rows {
                shelf.paint(strip, y, blend_width, &white, &mut sums);
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stitch_frames_feathered;
    use image::Rgba;
    use rstest::rstest;

    /// `count` frames of one size, each `step` to the right of and below the one before it.
    fn staircase(
        img: &RgbaImage,
        count: usize,
        step: (usize, usize),
    ) -> Vec<(&RgbaImage, usize, usize)> {
        let place = |k| (img, k * step.0, k * step.1);
        (0..count).map(place).collect()
    }

    /// Pixels computed for a row, and frames listed for it.
    fn work(shelf: &Shelf) -> (usize, usize) {
        match shelf {
            Shelf::Sums(frames) => (frames.iter().map(|f| f.columns.len()).sum(), frames.len()),
            Shelf::Tiles(tiles) => tiles.iter().fold((0, 0), |(pixels, listed), tile| {
                let blocks = tile.columns.len().next_multiple_of(BLOCK_PIXELS);
                let frames = tile.frames.len();
                (pixels + frames * blocks, listed + frames)
            }),
        }
    }

    /// Whatever the offsets, a row costs at most twice the pixels of the frames on it, and lists fewer frames than a
    /// block of them has pixels.
    #[rstest]
    #[case::a_pair(2, (1000, 1000), (0, 700), true)]
    #[case::a_pair_with_drift(2, (1000, 1000), (3, 700), true)]
    #[case::five_frames(5, (1000, 1000), (40, 600), true)]
    #[case::twenty_close_frames(20, (1000, 1000), (24, 5), false)]
    #[case::many_frames(300, (1000, 1000), (3, 2), false)]
    #[case::very_many_frames(1000, (1000, 1000), (3, 2), false)]
    #[case::narrow_tiles(4, (30, 100), (3, 2), false)]
    fn the_work_grows_with_the_pixels_of_the_frames(
        #[case] count: usize,
        #[case] (w, h): (usize, usize),
        #[case] step: (usize, usize),
        #[case] tiled: bool,
    ) {
        // Neither the layout nor the choice reads a pixel.
        let weights = vec![1.0; w * 4];
        let frames: Vec<Placed> = (0..count)
            .map(|k| Placed {
                raw: &[],
                columns: k * step.0..k * step.0 + w,
                rows: k * step.1..k * step.1 + h,
                weights: &weights,
            })
            .collect();
        let width = (count - 1) * step.0 + w;
        let mut all_tiles = true;
        for rows in between(frames.iter().flat_map(|f| [f.rows.start, f.rows.end])) {
            let shelf = Shelf::new(&rows, &frames, width, 30);
            all_tiles &= matches!(shelf, Shelf::Tiles(_));
            let on_row = frames.iter().filter(|f| covers(&f.rows, &rows)).count();
            let (pixels, listed) = work(&shelf);
            assert!(pixels <= 2 * on_row * w, "{pixels} for {on_row} frames");
            assert!(
                listed <= on_row * w / BLOCK_PIXELS,
                "{listed} for {on_row} frames"
            );
        }
        assert_eq!(all_tiles, tiled);
    }

    /// The canvas pixel by pixel, by the definition of the weights.
    fn plain(frames: &[(&RgbaImage, usize, usize)], (w, h): (u32, u32), blend: u32) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| {
            let mut sum = [0f32; 4];
            for (img, left, top) in frames {
                let (fx, fy) = (x.wrapping_sub(*left as u32), y.wrapping_sub(*top as u32));
                let Some(pixel) = img.get_pixel_checked(fx, fy) else {
                    continue;
                };
                let edge = (fx + 1)
                    .min(img.width() - fx)
                    .min(fy + 1)
                    .min(img.height() - fy);
                let mut weight = edge.min(blend) as f32 / blend as f32;
                if blend == 0 {
                    (sum, weight) = ([0.0; 4], 1.0);
                }
                for c in 0..3 {
                    sum[c] += weight * f32::from(pixel[c]);
                }
                sum[3] += weight;
            }
            let scale = 1.0 / sum[3];
            let mean = |c: usize| (sum[c] * scale + 0.5) as u8;
            let covered = Rgba([mean(0), mean(1), mean(2), 255]);
            if sum[3] > 0.0 {
                covered
            } else {
                Rgba([255; 4])
            }
        })
    }

    #[rstest]
    #[case::added_up(40, (30, 41), (3, 2))]
    #[case::added_up_with_gaps(5, (7, 9), (9, 5))]
    #[case::in_tiles(3, (150, 20), (31, 7))]
    fn every_way_to_paint_gives_the_plain_canvas(
        #[case] count: usize,
        #[case] (w, h): (u32, u32),
        #[case] step: (usize, usize),
    ) {
        let img = RgbaImage::from_fn(w, h, |x, y| {
            Rgba([x * 7, y * 5, x * y, x + y].map(|v| (v * 37 % 256) as u8))
        });
        let frames = staircase(&img, count, step);
        let offsets: Vec<_> = (frames.iter())
            .map(|(img, x, y)| (*img, *x as i64, *y as i64))
            .collect();
        for blend in [0, 1, 6, 1000] {
            let out = stitch_frames_feathered(&offsets, blend).unwrap();
            assert_eq!(
                out,
                plain(&frames, out.dimensions(), blend),
                "blend {blend}"
            );
        }
    }
}
