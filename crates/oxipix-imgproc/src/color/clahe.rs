//! Contrast limited adaptive histogram equalisation (`cv::createCLAHE`).
//!
//! The picture is cut into a grid of tiles (padded by reflection when its size is not a multiple of the grid).
//! Each tile gets a 256-entry look-up table from its clipped histogram, built from four interleaved counters so
//! the counting loop has no dependency chain. Every output pixel is then the bilinear blend of the four tables
//! of the tile centres around it. The four tables a pixel can need are interleaved, so a pixel is one 32-bit read,
//! and the pixels go in blocks whose arithmetic the compiler turns into vector code. Tables are built per tile
//! row and pixels are blended per output row on the rayon pool, in bands the calling thread takes part in, when
//! the `parallel` feature is on and the picture is large enough.

use crate::rows::for_each_shared_band;
use image::GrayImage;
use std::borrow::Cow;

/// Grey levels.
const BINS: usize = 256;

/// Pixels of a picture from which the rows of tiles, and of pixels, are shared between threads: 256x256.
const THREADS_FROM: usize = 1 << 16;

/// Pixels blended together.
const BLOCK: usize = 16;

/// Index `i` of a row of `n` pixels mirrored back into the row (`BORDER_REFLECT_101`); `i < 2 n - 1`.
fn reflect(i: usize, n: usize) -> usize {
    if i < n { i } else { 2 * (n - 1) - i }
}

/// The picture padded by reflection to `pw` x `ph`, or the picture itself when it already has that size.
fn padded(image: &GrayImage, (pw, ph): (usize, usize)) -> Cow<'_, [u8]> {
    let w = image.width() as usize;
    if pw == w && ph == image.height() as usize {
        return Cow::Borrowed(image.as_raw());
    }
    let mut data = Vec::with_capacity(pw * ph);
    for y in 0..ph {
        let row = &image.as_raw()[reflect(y, image.height() as usize) * w..][..w];
        data.extend_from_slice(row);
        data.extend((w..pw).map(|x| row[reflect(x, w)]));
    }
    Cow::Owned(data)
}

/// Histogram of the `tw` x `th` tile whose top-left pixel is `(x0, y0)` in the `pw`-wide `data`.
fn tile_histogram(
    data: &[u8],
    pw: usize,
    (x0, y0): (usize, usize),
    (tw, th): (usize, usize),
) -> [u32; BINS] {
    let mut parts = [[0u32; BINS]; 4];
    for y in y0..y0 + th {
        let (quads, rest) = data[y * pw + x0..][..tw].as_chunks::<4>();
        for quad in quads {
            for (part, p) in parts.iter_mut().zip(quad) {
                part[usize::from(*p)] += 1;
            }
        }
        for p in rest {
            parts[0][usize::from(*p)] += 1;
        }
    }
    std::array::from_fn(|i| parts.iter().map(|part| part[i]).sum())
}

/// Caps every bin at `limit` and spreads the clipped counts evenly, handing the remainder to every
/// `256 / remainder`-th bin, exactly as OpenCV does.
fn clip_histogram(hist: &mut [u32; BINS], limit: u32) {
    let clipped: u32 = hist.iter().map(|c| c.saturating_sub(limit)).sum();
    hist.iter_mut().for_each(|c| *c = (*c).min(limit));
    let (batch, mut residual) = (clipped / BINS as u32, (clipped % BINS as u32) as usize);
    hist.iter_mut().for_each(|c| *c += batch);
    if let Some(step) = BINS.checked_div(residual) {
        for bin in (0..BINS).step_by(step.max(1)) {
            if residual == 0 {
                break;
            }
            hist[bin] += 1;
            residual -= 1;
        }
    }
}

/// How the picture is cut: tiles as `(columns, rows)`, their size, and the clip limit in pixels.
#[derive(Clone, Copy)]
struct Grid {
    tiles: (usize, usize),
    size: (usize, usize),
    limit: Option<u32>,
}

impl Grid {
    fn new((pw, ph): (usize, usize), (tx, ty): (usize, usize), clip_limit: f32) -> Self {
        let size = (pw / tx, ph / ty);
        let area = (size.0 * size.1) as f32;
        let limit = (clip_limit > 0.0).then(|| ((clip_limit * area / BINS as f32) as u32).max(1));
        Self {
            tiles: (tx, ty),
            size,
            limit,
        }
    }

    /// The look-up table of the tile whose top-left pixel is `origin` in the padded `data`.
    fn table(&self, data: &[u8], origin: (usize, usize)) -> [u8; BINS] {
        let mut hist = tile_histogram(data, self.tiles.0 * self.size.0, origin, self.size);
        if let Some(limit) = self.limit {
            clip_histogram(&mut hist, limit);
        }
        let scale = (BINS - 1) as f32 / (self.size.0 * self.size.1) as f32;
        let mut sum = 0u32;
        hist.map(|count| {
            sum += count;
            (sum as f32 * scale + 0.5) as u8
        })
    }

    /// One table per tile, row-major.
    fn tables(&self, data: &[u8]) -> Vec<[u8; BINS]> {
        let (tx, ty) = self.tiles;
        let mut tables = vec![[0u8; BINS]; tx * ty];
        let min = if data.len() >= THREADS_FROM {
            0
        } else {
            usize::MAX
        };
        for_each_shared_band(min, &mut tables, tx, |first, band| {
            for (k, row) in band.chunks_exact_mut(tx).enumerate() {
                for (col, table) in row.iter_mut().enumerate() {
                    *table = self.table(data, (col * self.size.0, (first + k) * self.size.1));
                }
            }
        });
        tables
    }

    /// Entries of one row of [`Grid::quads`]: one table per pair of neighbouring columns.
    fn stride(&self) -> usize {
        (self.tiles.0 + 1) * BINS
    }

    /// For `r` in `0..=rows` and `c` in `0..=columns`, the tables of the tile rows `r - 1` and `r` and columns
    /// `c - 1` and `c` (all clamped to the grid) interleaved: at `r * stride + c * BINS + level`, the bytes
    /// are, from the lowest, above left, above right, below left and below right.
    fn quads(&self, tables: &[[u8; BINS]]) -> Vec<u32> {
        let (tx, ty) = self.tiles;
        let mut quads = vec![0u32; (ty + 1) * self.stride()];
        for_each_shared_band(THREADS_FROM, &mut quads, self.stride(), |first, band| {
            for (k, row) in band.chunks_exact_mut(self.stride()).enumerate() {
                let r = first + k;
                let (above, below) = (r.saturating_sub(1) * tx, r.min(ty - 1) * tx);
                for (c, quad) in row.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
                    let (left, right) = (c.saturating_sub(1), c.min(tx - 1));
                    let (a, b) = (&tables[above + left], &tables[above + right]);
                    let (d, e) = (&tables[below + left], &tables[below + right]);
                    for (level, slot) in quad.iter_mut().enumerate() {
                        *slot = u32::from_le_bytes([a[level], b[level], d[level], e[level]]);
                    }
                }
            }
        });
        quads
    }
}

/// For every position along an axis of `n` pixels cut into tiles of `size`: the number of tile centres at or
/// before it, and the weight of the next centre.
fn blend_axis(n: usize, size: usize) -> impl Iterator<Item = (usize, f32)> {
    (0..n).map(move |i| {
        let at = i as f32 / size as f32 - 0.5;
        let first = at.floor();
        ((first + 1.0) as usize, at - first)
    })
}

/// Per column: where its table of quads starts in a row of them, and the weights of the left and right tables.
struct Columns {
    start: Vec<usize>,
    left: Vec<f32>,
    right: Vec<f32>,
}

/// The blend of `N` pixels: each `quad` is weighted across by `left` and `right`, then down by `wy`.
#[inline]
fn blend<const N: usize>(quads: &[u32; N], left: &[f32; N], right: &[f32; N], wy: f32) -> [u8; N] {
    let up = 1.0 - wy;
    let mut mixed = [0f32; N];
    for (i, out) in mixed.iter_mut().enumerate() {
        let level = |byte: u32| ((quads[i] >> (8 * byte)) & 255) as f32;
        let above = level(0) * left[i] + level(1) * right[i];
        let below = level(2) * left[i] + level(3) * right[i];
        *out = above * up + below * wy + 0.5;
    }
    mixed.map(|v| v as u8)
}

impl Columns {
    fn new(w: usize, tile: usize) -> Self {
        let (start, right): (Vec<_>, Vec<_>) =
            blend_axis(w, tile).map(|(c, t)| (c * BINS, t)).unzip();
        let left = right.iter().map(|t| 1.0 - t).collect();
        Self { start, left, right }
    }

    /// Blends one row of `source` levels into `out`; `quads` is the row of tables between the two nearest rows
    /// of tiles and `wy` the weight of the lower one.
    fn blend_row(&self, out: &mut [u8], source: &[u8], quads: &[u32], wy: f32) {
        let (blocks, rest) = out.as_chunks_mut::<BLOCK>();
        let (levels, last) = source.as_chunks::<BLOCK>();
        let (start, start_rest) = self.start.as_chunks::<BLOCK>();
        let (left, left_rest) = self.left.as_chunks::<BLOCK>();
        let (right, right_rest) = self.right.as_chunks::<BLOCK>();
        let columns = start.iter().zip(left).zip(right);
        for ((block, levels), ((start, left), right)) in blocks.iter_mut().zip(levels).zip(columns)
        {
            let read = std::array::from_fn(|i| quads[start[i] + usize::from(levels[i])]);
            *block = blend::<BLOCK>(&read, left, right, wy);
        }
        let columns = start_rest.iter().zip(left_rest).zip(right_rest);
        for ((slot, &v), ((&start, &left), &right)) in rest.iter_mut().zip(last).zip(columns) {
            *slot = blend(&[quads[start + usize::from(v)]], &[left], &[right], wy)[0];
        }
    }
}

/// Contrast limited adaptive histogram equalisation of a grey picture, like OpenCV's `CLAHE`.
///
/// `clip_limit` caps each histogram bin at `clip_limit * tile_area / 256` pixels (at least one) before the
/// look-up tables are built; zero or less turns clipping off. `tiles` is the grid as `(columns, rows)` and is
/// limited to the picture's size; OpenCV's default is `(8, 8)` with a limit of 40 (2 is common for documents).
/// A picture whose size is not a multiple of the grid is padded by reflection for the histograms only.
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::clahe::clahe;
///
/// // A dull picture whose grey levels only span 100..=109 ...
/// let dim = GrayImage::from_fn(64, 64, |x, y| Luma([100 + ((x * 7 + y * 3) % 10) as u8]));
/// let out = clahe(&dim, 40.0, (4, 4));
/// // ... is stretched over most of the range.
/// let (lo, hi) = out.iter().fold((255, 0), |(l, h), v| (l.min(*v), h.max(*v)));
/// assert!(hi - lo > 200);
/// ```
#[must_use]
pub fn clahe(image: &GrayImage, clip_limit: f32, tiles: (u32, u32)) -> GrayImage {
    let (w, h) = (image.width() as usize, image.height() as usize);
    if w == 0 || h == 0 {
        return image.clone();
    }
    let tx = (tiles.0 as usize).clamp(1, w);
    let ty = (tiles.1 as usize).clamp(1, h);
    let (pw, ph) = (w.div_ceil(tx) * tx, h.div_ceil(ty) * ty);
    let grid = Grid::new((pw, ph), (tx, ty), clip_limit);
    let tables = grid.tables(&padded(image, (pw, ph)));
    let quads = grid.quads(&tables);
    let columns = Columns::new(w, grid.size.0);
    let rows: Vec<_> = blend_axis(h, grid.size.1).collect();
    let mut out = vec![0u8; w * h];
    for_each_shared_band(THREADS_FROM, &mut out, w, |first, band| {
        for (k, row) in band.chunks_exact_mut(w).enumerate() {
            let (c, wy) = rows[first + k];
            let tables = &quads[c * grid.stride()..][..grid.stride()];
            columns.blend_row(row, &image.as_raw()[(first + k) * w..][..w], tables, wy);
        }
    });
    GrayImage::from_raw(image.width(), image.height(), out).expect("one byte per pixel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::equalize::equalize_hist;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use image::Luma;
    use rstest::rstest;

    /// The clipped, redistributed and accumulated lookup table of one tile of `area` pixels with `counts`.
    fn reference_table(mut counts: Vec<i64>, clip: f64, area: usize) -> [f64; BINS] {
        let cap = ((clip * area as f64 / 256.0) as i64).max(1);
        let excess: i64 = counts.iter().map(|c| (c - cap).max(0)).sum();
        counts
            .iter_mut()
            .for_each(|c| *c = (*c).min(cap) + excess / 256);
        let extra = (excess % 256) as usize;
        if let Some(step) = 256usize.checked_div(extra) {
            let step = step.max(1);
            (0..extra).for_each(|n| counts[n * step] += 1);
        }
        let mut table = [0f64; BINS];
        let mut run = 0;
        for (slot, c) in table.iter_mut().zip(&counts) {
            run += c;
            *slot = (run as f64 * 255.0 / area as f64).round();
        }
        table
    }

    /// Straightforward per-pixel CLAHE in f64 with its own bookkeeping, as the reference.
    fn reference(image: &GrayImage, clip: f64, (tx, ty): (usize, usize)) -> GrayImage {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let (tw, th) = (w.div_ceil(tx), h.div_ceil(ty));
        let grey = |x: usize, y: usize| {
            usize::from(
                image
                    .get_pixel(reflect(x, w) as u32, reflect(y, h) as u32)
                    .0[0],
            )
        };
        let mut lut = vec![vec![[0f64; BINS]; tx]; ty];
        for (j, tile_row) in lut.iter_mut().enumerate() {
            for (i, table) in tile_row.iter_mut().enumerate() {
                let mut counts = vec![0i64; BINS];
                for y in j * th..(j + 1) * th {
                    for x in i * tw..(i + 1) * tw {
                        counts[grey(x, y)] += 1;
                    }
                }
                *table = reference_table(counts, clip, tw * th);
            }
        }
        GrayImage::from_fn(w as u32, h as u32, |x, y| {
            let at = |p: usize, size: usize, n: usize| {
                let c = p as f64 / size as f64 - 0.5;
                let lo = c.floor();
                (
                    (lo.max(0.0) as usize),
                    ((lo + 1.0) as usize).min(n - 1),
                    c - lo,
                )
            };
            let (x0, x1, fx) = at(x as usize, tw, tx);
            let (y0, y1, fy) = at(y as usize, th, ty);
            let v = grey(x as usize, y as usize);
            let row = |j: usize| lut[j][x0][v] * (1.0 - fx) + lut[j][x1][v] * fx;
            Luma([(row(y0) * (1.0 - fy) + row(y1) * fy).round() as u8])
        })
    }

    fn worst_difference(a: &GrayImage, b: &GrayImage) -> u8 {
        a.iter()
            .zip(b.iter())
            .map(|(p, q)| p.abs_diff(*q))
            .max()
            .unwrap_or(0)
    }

    #[rstest]
    #[case::exact_grid((64, 48), 3.0, (4, 4))]
    #[case::padded_grid((67, 53), 2.0, (8, 8))]
    #[case::unclipped((40, 30), 0.0, (2, 3))]
    #[case::tight_clip((50, 50), 0.5, (5, 2))]
    #[case::one_tile((31, 17), 40.0, (1, 1))]
    fn matches_the_reference(
        #[case] (w, h): (u32, u32),
        #[case] clip: f32,
        #[case] tiles: (u32, u32),
    ) {
        let image = noise(w, h, 7);
        let out = clahe(&image, clip, tiles);
        let cap = if clip > 0.0 { f64::from(clip) } else { 1e12 };
        let want = reference(&image, cap, (tiles.0 as usize, tiles.1 as usize));
        assert!(worst_difference(&out, &want) <= 1, "{w}x{h} clip {clip}");
    }

    #[test]
    fn a_half_dark_half_bright_tile_maps_to_its_cumulative_share() {
        let image = GrayImage::from_fn(8, 8, |x, _| Luma([if x < 4 { 0 } else { 255 }]));
        let out = clahe(&image, 0.0, (1, 1));
        assert_eq!(out.get_pixel(0, 0).0[0], 128);
        assert_eq!(out.get_pixel(7, 7).0[0], 255);
    }

    #[test]
    fn clipping_lowers_the_contrast_the_tables_add() {
        let image = GrayImage::from_fn(64, 64, |x, y| Luma([120 + ((x + y) % 7) as u8]));
        let spread = |o: &GrayImage| {
            let (lo, hi) = o.iter().fold((255, 0), |(l, h), v| (l.min(*v), h.max(*v)));
            hi - lo
        };
        assert!(spread(&clahe(&image, 1.0, (2, 2))) < spread(&clahe(&image, 0.0, (2, 2))));
    }

    #[test]
    fn the_grid_is_limited_to_the_picture_and_tiny_pictures_work() {
        let image = noise(3, 2, 1);
        assert_eq!(clahe(&image, 2.0, (50, 0)).dimensions(), (3, 2));
        assert_eq!(
            clahe(&GrayImage::new(0, 4), 2.0, (2, 2)).dimensions(),
            (0, 4)
        );
        let one = GrayImage::from_pixel(1, 1, Luma([77]));
        assert_eq!(clahe(&one, 2.0, (8, 8)).dimensions(), (1, 1));
    }

    #[test]
    fn a_single_tile_without_clipping_follows_plain_equalisation() {
        let image = noise(40, 40, 3);
        let out = clahe(&image, 0.0, (1, 1));
        let plain = equalize_hist(&image);
        assert!(worst_difference(&out, &plain) <= 2);
    }

    #[test]
    fn pictures_large_enough_for_bands_still_match_the_reference() {
        let image = noise(600, 500, 5);
        let out = clahe(&image, 2.0, (8, 8));
        assert!(worst_difference(&out, &reference(&image, 2.0, (8, 8))) <= 1);
    }

    #[test]
    fn the_parallel_tile_tables_equal_the_sequential_ones() {
        let image = noise(130, 90, 9);
        let sequential = clahe(&image, 3.0, (6, 5));
        let forced = with_min_elements(1, || clahe(&image, 3.0, (6, 5)));
        assert_eq!(sequential, forced);
        let grid = Grid::new((132, 90), (6, 5), 3.0);
        let quads = grid.quads(&grid.tables(&padded(&image, (132, 90))));
        assert_eq!(quads.len(), 6 * 7 * BINS);
    }

    /// The single-precision blend of the four tables, one pixel at a time: the bytes `clahe` has always
    /// produced, which any faster loop has to reproduce exactly.
    fn pixelwise(image: &GrayImage, clip: f32, (tx, ty): (usize, usize)) -> GrayImage {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let size = (w.div_ceil(tx), h.div_ceil(ty));
        let padded = padded(image, (size.0 * tx, size.1 * ty));
        let grid = Grid::new((size.0 * tx, size.1 * ty), (tx, ty), clip);
        let tables: Vec<_> = (0..tx * ty)
            .map(|i| grid.table(&padded, (i % tx * size.0, i / tx * size.1)))
            .collect();
        let at = |p: u32, size: usize, n: usize| {
            let c = p as f32 / size as f32 - 0.5;
            let lo = c.floor();
            let hi = ((lo + 1.0) as usize).min(n - 1);
            (lo.max(0.0) as usize, hi, c - lo)
        };
        GrayImage::from_fn(w as u32, h as u32, |x, y| {
            let (x0, x1, fx) = at(x, size.0, tx);
            let (y0, y1, fy) = at(y, size.1, ty);
            let v = usize::from(image.get_pixel(x, y).0[0]);
            let row = |j: usize| {
                let left = f32::from(tables[j * tx + x0][v]) * (1.0 - fx);
                left + f32::from(tables[j * tx + x1][v]) * fx
            };
            Luma([(row(y0) * (1.0 - fy) + row(y1) * fy + 0.5) as u8])
        })
    }

    #[rstest]
    #[case::benchmark_small((451, 300), 2.0, (8, 8))]
    #[case::narrower_than_a_block((15, 40), 2.0, (3, 3))]
    #[case::one_block((16, 16), 4.0, (8, 8))]
    #[case::a_block_and_a_tail((17, 33), 0.0, (4, 2))]
    #[case::more_tiles_than_block_pixels((97, 61), 3.0, (40, 30))]
    #[case::one_tile((64, 48), 2.0, (1, 1))]
    #[case::above_the_thread_threshold((301, 257), 2.0, (8, 8))]
    fn the_bytes_equal_the_pixelwise_blend(
        #[case] (w, h): (u32, u32),
        #[case] clip: f32,
        #[case] (tx, ty): (u32, u32),
    ) {
        let image = noise(w, h, 11);
        let want = pixelwise(&image, clip, (tx as usize, ty as usize));
        assert_eq!(clahe(&image, clip, (tx, ty)), want);
        let forced = with_min_elements(1, || clahe(&image, clip, (tx, ty)));
        assert_eq!(forced, want);
    }
}
