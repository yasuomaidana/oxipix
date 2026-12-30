//! Grey-scale morphology with a rectangular window: erosion, dilation, opening, closing and the hats.
//!
//! The window is separable, so every output row is the extreme of the source rows in reach (down), followed by
//! the extreme of the shifted copies of that row (across). Radii up to 15 fold all their slices at once, eight vectors side
//! by side; larger ones use a doubling table: after `j` rounds `cur[x]` holds the extreme of `x..x + 2^j`, and one more
//! combination of two entries covers any window length, `O(log window)` passes. Each fold works on one vector of
//! 16 pixels at a time. Up to radius 7 two output rows are folded down the columns together, reading the rows their
//! windows share once. Pixels outside the picture do not take part (OpenCV's default border for `erode` and
//! `dilate`); [`erode_with_border`] can count them as 0 instead. With the `parallel` feature large pictures are
//! filtered in bands of rows.
//!
//! For radii up to 15, opening, closing, the hats and the gradient keep no whole intermediate picture: stripe by
//! stripe, one filter writes its rows into a small buffer, in every band of a large picture. A larger radius would
//! make the stripes filter too many rows twice: then the first filter writes the whole picture. The difference with
//! the source is always taken in place. In a rayon pool of one thread the filters stay on that thread.

use image::GrayImage;

use super::simd::morph::{fold, fold_into, fold_pair, fold_strided, fold_strided_tail_into};
use crate::bands::{OutBuf, extend_filled, filled, for_each_band_unless_single, pool_threads};

mod border;
mod edge_band;

pub use border::{Border, erode_with_border};
pub use edge_band::edge_band;

/// The value that never wins, used to pad the picture: the minimum (erosion) starts from 255, the maximum
/// (dilation, `MAX`) from 0.
const fn neutral<const MAX: bool>() -> u8 {
    if MAX { u8::MIN } else { u8::MAX }
}

/// Largest radius whose window is folded in one pass.
const FOLD_RADIUS: usize = 15;

/// Neighbours combined at once by the first step of a long window along a row.
const GROUP: usize = 4;

/// Smallest radius down the columns that is folded by blocks of rows ([`Herk`]) and not window by window.
const HERK_RADIUS: usize = 8;

/// Work buffers of the doubling table.
#[derive(Default)]
struct Table {
    cur: Vec<u8>,
    next: Vec<u8>,
}

impl Table {
    /// Turns `cur`, rows of `stride` bytes, into the extremes of `span` rows each, `span` being the largest
    /// power of two up to `len`; returns it. A `stride` of 1 runs along a single row.
    fn double<const MAX: bool>(&mut self, len: usize, stride: usize) -> usize {
        let mut span = 1;
        while span * 2 <= len {
            let n = self.cur.len() - span * stride;
            self.next.resize(n, 0);
            fold::<MAX, 2>([&self.cur, &self.cur[span * stride..]], &mut self.next);
            std::mem::swap(&mut self.cur, &mut self.next);
            span *= 2;
        }
        span
    }
}

/// The picture and the radii of one filter.
struct Plane<'a> {
    data: &'a [u8],
    width: usize,
    height: usize,
    rx: usize,
    ry: usize,
}

impl Plane<'_> {
    fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.width..(y + 1) * self.width]
    }

    /// The extreme down the columns of the `2 * ry + 1` rows around row `y`; rows outside the picture repeat the
    /// edge row, which is inside the window already.
    fn down_dyn<const MAX: bool>(&self, y: usize, out: &mut [u8]) {
        // Rows beyond the edge repeat the edge row, which is in the window already: the window shrinks.
        let (first, last) = (
            y.saturating_sub(self.ry),
            (y + self.ry).min(self.height - 1),
        );
        fold_strided::<MAX>(
            &self.data[first * self.width..],
            self.width,
            last - first + 1,
            out,
        );
    }

    /// [`Plane::down_dyn`] for row `y` and the row below it, which must exist: the rows that both windows hold are
    /// read once. Needs `ry > 0`.
    fn down_pair<const MAX: bool>(&self, y: usize, outs: [&mut [u8]; 2]) {
        let (first, last) = (
            (y + 1).saturating_sub(self.ry),
            (y + self.ry).min(self.height - 1),
        );
        // A window that the edge cuts short has no row of its own: a shared one does not change it.
        let above = y.checked_sub(self.ry).unwrap_or(first);
        let below = y + self.ry + 1;
        let below = if below < self.height { below } else { first };
        fold_pair::<MAX>(
            &self.data[first * self.width..],
            self.width,
            last - first + 1,
            [self.row(above), self.row(below)],
            outs,
        );
    }

    /// The doubling table of the rows that the output rows `first..first + count` read.
    fn table<const MAX: bool>(&self, first: usize, count: usize) -> (Table, usize) {
        let (width, ry) = (self.width, self.ry);
        let mut table = Table {
            cur: vec![neutral::<MAX>(); width * (count + 2 * ry)],
            ..Table::default()
        };
        let (from, to) = (
            first.saturating_sub(ry),
            (first + count + ry).min(self.height),
        );
        let at = (from + ry - first) * width;
        let source = &self.data[from * width..to * width];
        table.cur[at..at + source.len()].copy_from_slice(source);
        let span = table.double::<MAX>(2 * ry + 1, width);
        (table, span)
    }
}

/// `row` = the extreme of `previous`, the run so far (none at the start of a block), and the source row `src`
/// (none outside the picture, where the row does not count).
fn extend_run<const MAX: bool>(row: &mut [u8], previous: Option<&[u8]>, src: Option<&[u8]>) {
    match (previous, src) {
        (Some(run), Some(src)) => fold::<MAX, 2>([run, src], row),
        (Some(run), None) => row.copy_from_slice(run),
        (None, Some(src)) => row.copy_from_slice(src),
        (None, None) => row.fill(neutral::<MAX>()),
    }
}

/// Running extremes down the columns, after van Herk and Gil-Werman: the rows are cut into blocks of
/// `2 * ry + 1`; `before[e]` holds the extreme from the start of the block of row `e` to `e`, `after[e]` from `e`
/// to the end of the block. Any window of that many rows is then the extreme of one `after` row and one `before`
/// row, whatever the radius.
#[derive(Default)]
struct Herk {
    before: Vec<u8>,
    after: Vec<u8>,
}

impl Herk {
    /// Rebuilds both tables for the output rows `first..first + count`, which read the rows `first - ry` on;
    /// rows outside the picture do not count.
    fn build<const MAX: bool>(&mut self, plane: &Plane, first: usize, count: usize) {
        let (width, ry) = (plane.width, plane.ry);
        let (rows, block) = (count + 2 * ry, 2 * ry + 1);
        let start = first as isize - ry as isize;
        let source = |e: usize| {
            let y = start + e as isize;
            (0..plane.height as isize)
                .contains(&y)
                .then(|| plane.row(y as usize))
        };
        self.before.resize(rows * width, 0);
        self.after.resize(rows * width, 0);
        for e in 0..rows {
            let (done, row) = self.before.split_at_mut(e * width);
            let previous = (e % block != 0).then(|| &done[(e - 1) * width..]);
            extend_run::<MAX>(&mut row[..width], previous, source(e));
        }
        for e in (0..rows).rev() {
            let (row, done) = self.after.split_at_mut((e + 1) * width);
            let next = (e % block != block - 1 && e + 1 != rows).then(|| &done[..width]);
            extend_run::<MAX>(&mut row[e * width..], next, source(e));
        }
    }

    /// The extreme of the window of output row `k` (counted from the `first` of [`Herk::build`]).
    fn row<const MAX: bool>(&self, ry: usize, width: usize, k: usize, out: &mut [u8]) {
        let low = &self.after[k * width..(k + 1) * width];
        let high = &self.before[(k + 2 * ry) * width..(k + 2 * ry + 1) * width];
        fold::<MAX, 2>([low, high], out);
    }
}

/// The extreme along `line`, a row with `rx` neutral values on each side, into the `out.len()` window centres.
#[inline(always)]
fn across<'a, const MAX: bool>(
    line: &[u8],
    rx: usize,
    table: &mut Table,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    match rx {
        0 => out.zip_from(line, line, |a, _| a),
        1 => fold_into::<MAX, 3>(std::array::from_fn(|k| &line[k..]), out),
        2 => fold_into::<MAX, 5>(std::array::from_fn(|k| &line[k..]), out),
        3 => fold_into::<MAX, 7>(std::array::from_fn(|k| &line[k..]), out),
        4..=FOLD_RADIUS => {
            // The extreme of every `GROUP` neighbours once, then of the groups that tile the window; the last
            // group overlaps the one before it, which does not change an extreme.
            let len = 2 * rx + 1;
            table.cur.resize(out.len() + len - GROUP, 0);
            fold_strided::<MAX>(line, 1, GROUP, &mut table.cur);
            fold_strided_tail_into::<MAX>(&table.cur, GROUP, len / GROUP, len - GROUP, out)
        }
        _ => {
            let len = 2 * rx + 1;
            table.cur.clear();
            table.cur.extend_from_slice(line);
            let span = table.double::<MAX>(len, 1);
            fold_into::<MAX, 2>([&table.cur, &table.cur[len - span..]], out)
        }
    }
}

/// Writes the output rows from `first` on into `band`.
fn filter_band<'a, const MAX: bool>(plane: &Plane, first: usize, band: OutBuf<'a>) -> &'a mut [u8] {
    let (width, rx, ry) = (plane.width, plane.rx, plane.ry);
    let count = band.len() / width;
    let columns = (ry > FOLD_RADIUS).then(|| plane.table::<MAX>(first, count));
    // The rows folded down the columns: of this output row and, where two are folded together, of the next.
    let paired = (1..HERK_RADIUS).contains(&ry);
    let line = |len| vec![neutral::<MAX>(); len];
    let mut lines = [
        line(width + 2 * rx),
        line(if paired { width + 2 * rx } else { 0 }),
    ];
    let mut table = Table::default();
    let (mut herk, chunk) = (Herk::default(), 4 * ry.max(1));
    let use_herk = (HERK_RADIUS..=FOLD_RADIUS).contains(&ry);
    band.write_rows(width, |k, dst| {
        let y = first + k;
        let [this, next] = &mut lines;
        let middle = &mut this[rx..rx + width];
        if use_herk {
            if k % chunk == 0 {
                herk.build::<MAX>(plane, y, chunk.min(count - k));
            }
            herk.row::<MAX>(ry, width, k % chunk, middle);
        } else if paired && k % 2 == 1 {
            return across::<MAX>(next, rx, &mut table, dst);
        } else if paired && k + 1 < count {
            plane.down_pair::<MAX>(y, [middle, &mut next[rx..rx + width]]);
        } else if let Some((down, span)) = &columns {
            let lower = (k + 2 * ry + 1 - span) * width;
            fold::<MAX, 2>([&down.cur[k * width..], &down.cur[lower..]], middle);
        } else if ry == 0 {
            middle.copy_from_slice(plane.row(y));
        } else {
            plane.down_dyn::<MAX>(y, middle);
        }
        across::<MAX>(this, rx, &mut table, dst)
    })
}

/// Output pixels from which the bands run in parallel (macOS raises it to the floor of [`for_each_band`]).
const PARALLEL_MIN: usize = 1 << 17;

/// Builds an image of the size of `image`, band by band of `block` rows or a multiple of it: `work(plane,
/// first_row, band)` writes the rows of one band.
fn banded<F>(
    image: &GrayImage,
    (rx, ry): (u32, u32),
    block: impl Fn(&Plane) -> usize,
    work: F,
) -> GrayImage
where
    F: for<'b> Fn(&Plane, usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    let (w, h) = image.dimensions();
    if w == 0 || h == 0 {
        return image.clone();
    }
    let (width, height) = (w as usize, h as usize);
    // A radius beyond the far edge reaches no further pixel.
    let plane = Plane {
        data: &image.as_raw()[..width * height],
        width,
        height,
        rx: (rx as usize).min(width - 1),
        ry: (ry as usize).min(height - 1),
    };
    let block = block(&plane);
    let out = filled(width * height, |out| {
        for_each_band_unless_single(
            PARALLEL_MIN,
            PARALLEL_MIN,
            out,
            width * block,
            |first, band| work(&plane, first * block, band),
        )
    });
    GrayImage::from_raw(w, h, out).expect("the buffer has width * height bytes")
}

/// Rows of one band of a single filter. A band with a column table reads `2 * ry` rows beyond its own, so it
/// gets rows to match.
fn block(plane: &Plane) -> usize {
    if plane.ry > FOLD_RADIUS {
        4 * plane.ry
    } else {
        1
    }
}

/// The `MAX` filter of `image`, with `finish(offset, pixels)` applied to every band of the result, `offset` being
/// the position of its first pixel in the picture.
fn filter_then<const MAX: bool>(
    image: &GrayImage,
    rx: u32,
    ry: u32,
    finish: impl Fn(usize, &mut [u8]) + Sync,
) -> GrayImage {
    banded(image, (rx, ry), block, |plane, first, band| {
        let done = filter_band::<MAX>(plane, first, band);
        finish(first * plane.width, done);
        done
    })
}

fn filter<const MAX: bool>(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
    filter_then::<MAX>(image, rx, ry, |_, _| {})
}

/// Bytes of one stripe of a composite, small enough for the first-level cache together with its source.
const STRIPE: usize = 1 << 15;

/// Rows of one stripe: [`STRIPE`] bytes, and enough rows that the `2 * ry` which a band filters twice stay a
/// small part of it.
fn stripe(plane: &Plane) -> usize {
    (STRIPE / plane.width).max(16 * plane.ry).max(1)
}

/// Rows of one band of a composite: the picture in equal parts, as many for every thread, each about a stripe or
/// more. Bands of whole stripes would leave some threads with far more rows than others.
fn share(plane: &Plane) -> usize {
    let threads = pool_threads();
    let each = (plane.height / (threads * stripe(plane))).max(1);
    plane.height.div_ceil(threads * each)
}

/// The rows of the first filter that the current stripe of the second one reads.
struct Rolling {
    data: Vec<u8>,
    rows: std::ops::Range<usize>,
}

impl Rolling {
    /// Moves on to the rows `need` of the `MAX` filter of `plane`; rows that are held already are kept.
    fn advance<const MAX: bool>(&mut self, plane: &Plane, need: std::ops::Range<usize>) {
        let width = plane.width;
        let kept = need.start..self.rows.end.max(need.start);
        let dropped = (kept.start - self.rows.start) * width;
        self.data.drain(..dropped.min(self.data.len()));
        extend_filled(&mut self.data, (need.end - kept.end) * width, |out| {
            filter_band::<MAX>(plane, kept.end, out)
        });
        self.rows = need;
    }
}

/// The `SECOND` filter of the `FIRST` one (`true` is dilation), with `finish(source, pixels)` applied to every
/// part of the result, `source` being the same pixels of `image`.
fn compose<const FIRST: bool, const SECOND: bool>(
    image: &GrayImage,
    rx: u32,
    ry: u32,
    finish: impl Fn(&[u8], &mut [u8]) + Sync,
) -> GrayImage {
    let source = &image.as_raw()[..];
    let against = |offset: usize, done: &mut [u8]| finish(&source[offset..][..done.len()], done);
    if ry as usize > FOLD_RADIUS {
        let whole = filter::<FIRST>(image, rx, ry);
        return filter_then::<SECOND>(&whole, rx, ry, against);
    }
    banded(image, (rx, ry), share, |plane, first, band| {
        let (width, ry, rows) = (plane.width, plane.ry, stripe(plane));
        let mut rolling = Rolling {
            data: Vec::new(),
            rows: 0..0,
        };
        band.write_rows(width * rows, |k, out| {
            let start = first + k * rows;
            let end = start + out.len() / width;
            let need = start.saturating_sub(ry)..(end + ry).min(plane.height);
            rolling.advance::<FIRST>(plane, need.clone());
            let middle = Plane {
                data: &rolling.data,
                height: need.len(),
                ..*plane
            };
            let done = filter_band::<SECOND>(&middle, start - need.start, out);
            against(start * width, done);
            done
        })
    })
}

/// Erosion: the minimum over the `(2 * rx + 1) x (2 * ry + 1)` window around every pixel.
#[must_use]
pub fn erode(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
    filter::<false>(image, rx, ry)
}

/// Dilation: the maximum over the `(2 * rx + 1) x (2 * ry + 1)` window around every pixel.
#[must_use]
pub fn dilate(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
    filter::<true>(image, rx, ry)
}

/// Opening: erosion then dilation; removes bright specks smaller than the window.
#[must_use]
pub fn open(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
    compose::<false, true>(image, rx, ry, |_, _| {})
}

/// Closing: dilation then erosion; fills dark holes smaller than the window.
#[must_use]
pub fn close(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
    compose::<true, false>(image, rx, ry, |_, _| {})
}

/// White top-hat: the picture minus its opening, the bright specks the opening removed.
#[must_use]
pub fn top_hat(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
    compose::<false, true>(image, rx, ry, |source, opened| {
        for (o, &s) in opened.iter_mut().zip(source) {
            *o = s.saturating_sub(*o);
        }
    })
}

/// Black top-hat: the closing minus the picture, the dark holes the closing filled.
#[must_use]
pub fn black_hat(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
    compose::<true, false>(image, rx, ry, |source, closed| {
        subtract_from(closed, source)
    })
}

/// `a - b` in place, stopping at 0.
fn subtract_from(a: &mut [u8], b: &[u8]) {
    for (a, &b) in a.iter_mut().zip(b) {
        *a = a.saturating_sub(b);
    }
}

/// Morphological gradient: dilation minus erosion, the outline of bright regions.
#[must_use]
pub fn gradient(image: &GrayImage, rx: u32, ry: u32) -> GrayImage {
    if ry as usize > FOLD_RADIUS {
        let low = erode(image, rx, ry);
        return filter_then::<true>(image, rx, ry, |offset, high| {
            subtract_from(high, &low.as_raw()[offset..]);
        });
    }
    banded(image, (rx, ry), stripe, |plane, first, band| {
        let (width, rows) = (plane.width, stripe(plane));
        let mut low = Vec::new();
        band.write_rows(width * rows, |k, out| {
            let start = first + k * rows;
            low.clear();
            extend_filled(&mut low, out.len(), |buf| {
                filter_band::<false>(plane, start, buf)
            });
            let high = filter_band::<true>(plane, start, out);
            subtract_from(high, &low);
            high
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise as seeded;
    use image::Luma;
    use rstest::rstest;

    fn noise(w: u32, h: u32) -> GrayImage {
        seeded(w, h, 0x9E37_79B9)
    }

    /// `a - b` per pixel, stopping at 0, as a new image.
    fn subtract(a: &GrayImage, b: &GrayImage) -> GrayImage {
        let data = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| x.saturating_sub(*y))
            .collect();
        GrayImage::from_raw(a.width(), a.height(), data).expect("same size as the inputs")
    }

    /// Direct window extreme, ignoring the pixels outside the picture.
    fn naive(image: &GrayImage, rx: u32, ry: u32, min: bool) -> GrayImage {
        GrayImage::from_fn(image.width(), image.height(), |x, y| {
            let (w, h) = image.dimensions();
            let window = (y.saturating_sub(ry)..=(y + ry).min(h - 1))
                .flat_map(|v| (x.saturating_sub(rx)..=(x + rx).min(w - 1)).map(move |u| (u, v)));
            let values = window.map(|(u, v)| image.get_pixel(u, v).0[0]);
            Luma([if min { values.min() } else { values.max() }.unwrap()])
        })
    }

    #[rstest]
    #[case(17, 13, 0, 0)]
    #[case(17, 13, 1, 1)]
    #[case(40, 31, 2, 2)]
    #[case(40, 31, 3, 1)]
    #[case(9, 7, 4, 4)]
    #[case(5, 5, 9, 9)]
    #[case(1, 1, 2, 2)]
    fn erode_and_dilate_match_the_direct_window(
        #[case] w: u32,
        #[case] h: u32,
        #[case] rx: u32,
        #[case] ry: u32,
    ) {
        let image = noise(w, h);
        assert_eq!(erode(&image, rx, ry), naive(&image, rx, ry, true));
        assert_eq!(dilate(&image, rx, ry), naive(&image, rx, ry, false));
    }

    /// Widths around the block of the fold, every radius that has its own branch and some that reach past the
    /// picture.
    #[rstest]
    fn every_radius_matches_the_direct_window(
        #[values((1, 9), (31, 8), (32, 8), (33, 9), (71, 40))] size: (u32, u32),
        #[values(0, 1, 2, 3, 4, 7, 9, 10, 15, 16, 100)] rx: u32,
        #[values(0, 1, 2, 3, 4, 7, 9, 10, 15, 16, 100)] ry: u32,
    ) {
        let image = noise(size.0, size.1);
        assert_eq!(erode(&image, rx, ry), naive(&image, rx, ry, true));
        assert_eq!(dilate(&image, rx, ry), naive(&image, rx, ry, false));
    }

    /// Windows folded in groups along the rows and by blocks of rows down the columns, on pictures that are
    /// taller than several blocks and not a multiple of one.
    #[rstest]
    fn long_windows_match_the_direct_window(
        #[values((50, 70), (33, 41), (200, 3))] size: (u32, u32),
        #[values((4, 8), (9, 10), (15, 15), (12, 9), (5, 14), (8, 0))] radii: (u32, u32),
    ) {
        let image = noise(size.0, size.1);
        assert_eq!(
            erode(&image, radii.0, radii.1),
            naive(&image, radii.0, radii.1, true)
        );
        assert_eq!(
            dilate(&image, radii.0, radii.1),
            naive(&image, radii.0, radii.1, false)
        );
    }

    /// Forces the bands on (with the `parallel` feature they run on the pool).
    #[rstest]
    fn bands_equal_one_pass(
        #[values(0, 2, 5, 11, 16)] rx: u32,
        #[values(0, 2, 5, 11, 16)] ry: u32,
    ) {
        let image = noise(97, 301);
        let banded = crate::testing::with_min_elements(0, || {
            (erode(&image, rx, ry), dilate(&image, rx, ry))
        });
        assert_eq!(banded, (erode(&image, rx, ry), dilate(&image, rx, ry)));
    }

    #[test]
    fn bytes_after_the_picture_are_ignored() {
        let exact = noise(40, 12);
        let mut long = exact.as_raw().clone();
        long.extend([0, 255, 7]);
        let long = GrayImage::from_raw(40, 12, long).unwrap();
        assert_eq!(erode(&long, 2, 2), erode(&exact, 2, 2));
    }

    /// The composites written as whole passes of `erode` and `dilate`, the definition they must equal.
    fn assert_composites(image: &GrayImage, rx: u32, ry: u32) {
        let (low, high) = (erode(image, rx, ry), dilate(image, rx, ry));
        let (opened, closed) = (dilate(&low, rx, ry), erode(&high, rx, ry));
        assert_eq!(open(image, rx, ry), opened);
        assert_eq!(close(image, rx, ry), closed);
        assert_eq!(top_hat(image, rx, ry), subtract(image, &opened));
        assert_eq!(black_hat(image, rx, ry), subtract(&closed, image));
        assert_eq!(gradient(image, rx, ry), subtract(&high, &low));
    }

    /// Wide enough that a picture is filtered in several stripes; heights around one stripe and radii on both
    /// sides of the direct fold.
    #[rstest]
    fn composites_equal_their_passes_across_stripes(
        #[values((2000, 1), (2000, 47), (2000, 130), (9000, 40), (33, 21))] size: (u32, u32),
        #[values((0, 0), (3, 3), (1, 0), (0, 2), (4, 4), (2, 9), (5, 100))] radii: (u32, u32),
    ) {
        assert_composites(&noise(size.0, size.1), radii.0, radii.1);
    }

    /// Forces the bands on (with the `parallel` feature they run on the pool), over the stripes of a small
    /// picture and over one large enough to be filtered in two whole passes.
    #[rstest]
    fn banded_composites_equal_their_passes(
        #[values(131, 301)] height: u32,
        #[values(0, 2, 3, 11, 16)] ry: u32,
    ) {
        let image = noise(900, height);
        crate::testing::with_min_elements(0, || assert_composites(&image, 2, ry));
    }

    #[test]
    fn hats_pick_out_specks_and_holes() {
        let mut image = GrayImage::from_pixel(15, 15, Luma([100]));
        image.put_pixel(7, 7, Luma([200]));
        assert_eq!(top_hat(&image, 1, 1).get_pixel(7, 7).0[0], 100);
        assert_eq!(top_hat(&image, 1, 1).get_pixel(0, 0).0[0], 0);
        let mut holes = GrayImage::from_pixel(15, 15, Luma([100]));
        holes.put_pixel(7, 7, Luma([20]));
        assert_eq!(black_hat(&holes, 1, 1).get_pixel(7, 7).0[0], 80);
    }

    #[test]
    fn an_empty_picture_is_returned_unchanged() {
        let empty = GrayImage::new(0, 4);
        assert_eq!(erode(&empty, 2, 2), empty);
        assert_eq!(top_hat(&empty, 2, 2), empty);
        assert_eq!(gradient(&empty, 2, 2), empty);
    }
}
