//! Contrast limited adaptive histogram equalisation (`cv::createCLAHE`).
//!
//! The picture is cut into a grid of tiles (padded by reflection when its size is not a multiple of the grid).
//! Each tile gets a 256-entry look-up table from its clipped histogram, built from four interleaved counters so
//! the counting loop has no dependency chain. Every output pixel is then the bilinear blend of the four tables
//! of the tile centres around it; the column and row weights are computed once, so the pixel loop is four table
//! reads and a few multiplies and never allocates. Tables are built per tile row and pixels are blended per
//! output row on the rayon pool when the `parallel` feature is on and the picture is large enough.

use crate::imgproc::rows::{PARALLEL_MIN_ELEMENTS, for_each_band, for_each_band_with};
use image::GrayImage;
use std::borrow::Cow;

/// Grey levels.
const BINS: usize = 256;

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

/// One table per tile, row-major, `BINS` bytes each.
fn tile_tables(data: &[u8], pw: usize, (tx, ty): (usize, usize), clip_limit: f32) -> Vec<u8> {
    let (tw, th) = (pw / tx, data.len() / pw / ty);
    let area = (tw * th) as f32;
    let limit = (clip_limit > 0.0).then(|| ((clip_limit * area / BINS as f32) as u32).max(1));
    let scale = (BINS - 1) as f32 / area;
    let mut tables = vec![0u8; tx * ty * BINS];
    let min = if data.len() >= PARALLEL_MIN_ELEMENTS {
        0
    } else {
        usize::MAX
    };
    for_each_band_with(min, &mut tables, tx * BINS, |first, band| {
        for (k, row) in band.chunks_exact_mut(tx * BINS).enumerate() {
            for (col, table) in row.as_chunks_mut::<BINS>().0.iter_mut().enumerate() {
                let mut hist = tile_histogram(data, pw, (col * tw, (first + k) * th), (tw, th));
                if let Some(limit) = limit {
                    clip_histogram(&mut hist, limit);
                }
                let mut sum = 0u32;
                for (slot, count) in table.iter_mut().zip(hist) {
                    sum += count;
                    *slot = (sum as f32 * scale + 0.5) as u8;
                }
            }
        }
    });
    tables
}

/// For every position along an axis of `n` pixels cut into `tiles` tiles of `size`: the byte offsets of the two
/// nearest tile tables (`stride` bytes per tile) and the weight of the second.
fn blend_axis(n: usize, (tiles, size): (usize, usize), stride: usize) -> Vec<(usize, usize, f32)> {
    (0..n)
        .map(|i| {
            let at = i as f32 / size as f32 - 0.5;
            let first = at.floor();
            let (a, b) = (
                first.max(0.0) as usize,
                ((first + 1.0) as usize).min(tiles - 1),
            );
            (a * stride, b * stride, at - first)
        })
        .collect()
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
/// use oxipix::imgproc::clahe::clahe;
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
    let data = padded(image, (pw, ph));
    let tables = tile_tables(&data, pw, (tx, ty), clip_limit);
    let columns = blend_axis(w, (tx, pw / tx), BINS);
    let rows = blend_axis(h, (ty, ph / ty), tx * BINS);
    let mut out = vec![0u8; w * h];
    for_each_band(&mut out, w, |first, band| {
        for (k, row) in band.chunks_exact_mut(w).enumerate() {
            let (top, bottom, wy) = rows[first + k];
            let (top, bottom) = (&tables[top..][..tx * BINS], &tables[bottom..][..tx * BINS]);
            let source = &image.as_raw()[(first + k) * w..][..w];
            for ((pixel, level), &(a, b, wx)) in row.iter_mut().zip(source).zip(&columns) {
                let v = usize::from(*level);
                let blend = |t: &[u8]| f32::from(t[a + v]) * (1.0 - wx) + f32::from(t[b + v]) * wx;
                *pixel = (blend(top) * (1.0 - wy) + blend(bottom) * wy + 0.5) as u8;
            }
        }
    });
    GrayImage::from_raw(image.width(), image.height(), out).expect("one byte per pixel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgproc::equalize::equalize_hist;
    use crate::imgproc::rows::with_min_elements;
    use crate::imgproc::testing::noise;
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
        let data = padded(&image, (132, 90));
        let big = tile_tables(&data, 132, (6, 5), 3.0);
        assert_eq!(big.len(), 6 * 5 * BINS);
    }
}
