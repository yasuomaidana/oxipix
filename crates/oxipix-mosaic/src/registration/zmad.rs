//! The search behind [`super::detect_strip_overlap_zmad`].
//!
//! The score of an overlap is a sum of `f64` rounded at every step, so only the same additions in the same order give
//! the same bits. That is slow. The search therefore ranks all overlaps by the exact value of the same formula, which
//! integers give in any order, and computes the rounded score only for those that rounding could make the best.

use super::OverlapAxis;
use image::RgbaImage;
use oxipix_core::rows::for_each_shared_band;
use std::ops::RangeInclusive;

/// Pixels between two samples across the stitching axis.
const CROSS_STEP: usize = 3;
/// Samples below which the calling thread works alone.
const PARALLEL_MIN_SAMPLES: usize = 1 << 17;
/// Samples whose brightness sums and differences add up to less than 2^32.
const BLOCK: usize = 1 << 16;

/// The brightness of every third pixel of consecutive lines across the stitching axis.
struct Lines {
    /// Red, green and blue of each sample added up, line after line.
    sums: Vec<u16>,
    /// Samples per line.
    len: usize,
    /// The sum over each line of a third of every sample, rounded down.
    totals: Vec<u64>,
}

impl Lines {
    /// `count` lines of `img` from line `first` on, each over the first `cross` pixels.
    fn new(img: &RgbaImage, axis: OverlapAxis, first: usize, count: usize, cross: usize) -> Self {
        let len = cross.div_ceil(CROSS_STEP);
        let mut sums = vec![0; len * count];
        let read = match axis {
            OverlapAxis::Vertical => read_rows,
            OverlapAxis::Horizontal => read_columns,
        };
        for_each_shared_band(PARALLEL_MIN_SAMPLES, &mut sums, len, |k, band| {
            read(img, first + k, len, band);
        });
        let total = |line: &[u16]| line.chunks(BLOCK).map(thirds).sum();
        let totals = sums.chunks_exact(len).map(total).collect();
        Self { sums, len, totals }
    }

    fn line(&self, k: usize) -> &[u16] {
        &self.sums[k * self.len..][..self.len]
    }
}

/// The sum of `v / 3` over at most [`BLOCK`] values.
fn thirds(values: &[u16]) -> u64 {
    values.iter().map(|v| u32::from(v / 3)).sum::<u32>().into()
}

/// Red, green and blue of the pixel that `bytes` begins with, added up.
fn brightness(bytes: &[u8]) -> u16 {
    u16::from(bytes[0]) + u16::from(bytes[1]) + u16::from(bytes[2])
}

/// Fills `band` with lines of `len` samples, which are the rows of `img` from `first` on.
fn read_rows(img: &RgbaImage, first: usize, len: usize, band: &mut [u16]) {
    let stride = img.width() as usize * 4;
    let rows = img.as_raw()[first * stride..].chunks_exact(stride);
    for (line, row) in band.chunks_exact_mut(len).zip(rows) {
        for (sample, pixels) in line.iter_mut().zip(row.chunks(CROSS_STEP * 4)) {
            *sample = brightness(pixels);
        }
    }
}

/// Fills `band` with lines of `len` samples, which are the columns of `img` from `first` on.
fn read_columns(img: &RgbaImage, first: usize, len: usize, band: &mut [u16]) {
    let stride = img.width() as usize * 4;
    let rows = img.as_raw().chunks_exact(stride).step_by(CROSS_STEP);
    for (cross, row) in rows.take(len).enumerate() {
        let samples = band.iter_mut().skip(cross).step_by(len);
        for (sample, pixel) in samples.zip(row[first * 4..].as_chunks::<4>().0) {
            *sample = brightness(pixel);
        }
    }
}

/// The parts of two strips that any overlap up to `most` compares.
struct Search {
    /// The last `most` lines of the first strip.
    a: Lines,
    /// The first `most` lines of the second strip.
    b: Lines,
    most: usize,
}

/// What the scores of one overlap need besides the samples.
struct Sums {
    /// Sums of [`Lines::totals`] over the lines of the first and of the second strip.
    a: u64,
    b: u64,
    count: u64,
}

impl Search {
    /// The lines that an overlap of `overlap` compares: roughly 15 depths.
    fn pairs(&self, overlap: usize) -> impl Iterator<Item = (usize, usize)> {
        let start = self.most - overlap;
        (0..overlap)
            .step_by((overlap / 15).max(1))
            .map(move |depth| (start + depth, depth))
    }

    fn sums(&self, overlap: usize) -> Sums {
        let zero = Sums {
            a: 0,
            b: 0,
            count: 0,
        };
        self.pairs(overlap).fold(zero, |sums, (a, b)| Sums {
            a: sums.a + self.a.totals[a],
            b: sums.b + self.b.totals[b],
            count: sums.count + self.a.len as u64,
        })
    }

    /// Mean absolute difference between the zero-mean brightness of both strips.
    fn score(&self, overlap: usize) -> f64 {
        let sums = self.sums(overlap);
        let count = sums.count as f64;
        let (mean_a, mean_b) = (sums.a as f64 / count, sums.b as f64 / count);
        let mut total = 0.0f64;
        for (a, b) in self.pairs(overlap) {
            for (a, b) in self.a.line(a).iter().zip(self.b.line(b)) {
                let zero_mean_a = f64::from(*a) / 3.0 - mean_a;
                let zero_mean_b = f64::from(*b) / 3.0 - mean_b;
                total += (zero_mean_a - zero_mean_b).abs();
            }
        }
        total / count
    }

    /// The least and the largest value that [`Self::score`] can have.
    ///
    /// Without rounding the score is the sum of `|a - b - shift| / 3` over the `count` samples, divided by `count`,
    /// where `shift` is three times the difference of the means. With `shift = whole + part / count` and `whole` an
    /// integer, `|d - shift|` is `|d - whole|` plus `part / count` where `d <= whole` and minus it elsewhere.
    fn bounds(&self, overlap: usize) -> (f64, f64) {
        let sums = self.sums(overlap);
        let count = sums.count as i64;
        let shift = 3 * (sums.a as i64 - sums.b as i64);
        let (whole, part) = (shift.div_euclid(count), shift.rem_euclid(count));
        let (mut total, mut below) = (0, 0);
        for (a, b) in self.pairs(overlap) {
            let line = distance(self.a.line(a), self.b.line(b), whole as i16);
            total += line.0;
            below += line.1;
        }
        let surplus = part as f64 * (2 * below as i64 - count) as f64 / count as f64;
        let score = (total as f64 + surplus) / (3 * count) as f64;
        // Each term of the rounded sum is off by less than 4096 half-units of `f64::EPSILON` (its parts are at most
        // 510), and each of the `count` additions by at most half a unit of the sum so far, which is at most
        // `count * score`. Twice that is allowed, which also covers the few operations above.
        let slack = f64::EPSILON * (4096.0 + (count + 8) as f64 * (score + 1.0));
        (score - slack, score + slack)
    }
}

/// The sum of `|a - b - shift|` over two lines, and the number of samples with `a - b <= shift`.
fn distance(a: &[u16], b: &[u16], shift: i16) -> (u64, u64) {
    let blocks = a.chunks(BLOCK).zip(b.chunks(BLOCK));
    blocks.fold((0, 0), |(total, below), (a, b)| {
        let (mut sum, mut count) = (0u32, 0u32);
        for (a, b) in a.iter().zip(b) {
            // Brightness sums are at most 765, so nothing here leaves the range of `i16`.
            let off = (*a as i16).wrapping_sub(*b as i16).wrapping_sub(shift);
            sum += u32::from(off.unsigned_abs());
            count += u32::from(off <= 0);
        }
        (total + u64::from(sum), below + u64::from(count))
    })
}

/// The overlap in `overlaps` with the smallest score, the first one of equals, and that score. Both strips have at
/// least as many lines as the largest overlap and at least `cross` pixels across, which is not 0.
pub(super) fn search(
    (img_a, img_b): (&RgbaImage, &RgbaImage),
    axis: OverlapAxis,
    overlaps: RangeInclusive<u32>,
    cross: u32,
) -> (u32, f64) {
    let (least, most) = (*overlaps.start(), *overlaps.end() as usize);
    let extent = match axis {
        OverlapAxis::Vertical => img_a.height(),
        OverlapAxis::Horizontal => img_a.width(),
    };
    let cross = cross as usize;
    let search = Search {
        a: Lines::new(img_a, axis, extent as usize - most, most, cross),
        b: Lines::new(img_b, axis, 0, most, cross),
        most,
    };

    let mut bounds = vec![(0.0, 0.0); overlaps.count()];
    let threshold = (PARALLEL_MIN_SAMPLES / (15 * search.a.len)).max(2);
    for_each_shared_band(threshold, &mut bounds, 1, |first, band| {
        for (k, bounds) in band.iter_mut().enumerate() {
            *bounds = search.bounds(least as usize + first + k);
        }
    });

    let limit = bounds.iter().map(|b| b.1).fold(f64::MAX, f64::min);
    let mut best = (least, f64::MAX);
    let mut candidates = (least..).zip(&bounds).filter(|(_, b)| b.0 <= limit);
    // No score is below 0, so blank pages need no second look.
    while best.1 > 0.0
        && let Some((overlap, _)) = candidates.next()
    {
        let score = search.score(overlap as usize);
        if score < best.1 {
            best = (overlap, score);
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxipix_core::testing::noise;
    use rstest::rstest;

    /// Noise in three channels, `darker` levels below a page of noise.
    fn strip(w: u32, h: u32, seed: u32, darker: u8) -> RgbaImage {
        let grey = noise(3 * w, h, seed);
        RgbaImage::from_fn(w, h, |x, y| {
            let level = |c| grey.get_pixel(3 * x + c, y).0[0].saturating_sub(darker);
            image::Rgba([level(0), level(1), level(2), 255])
        })
    }

    /// The means of the strips differ by a fraction in every case, and the last lines have more than [`BLOCK`]
    /// samples.
    #[rstest]
    #[case((1, 40), 0)]
    #[case((200, 60), 0)]
    #[case((200, 60), 90)]
    #[case((197_000, 20), 7)]
    fn the_rounded_score_is_within_its_bounds(#[case] (w, h): (u32, u32), #[case] darker: u8) {
        let axis = OverlapAxis::Vertical;
        let (count, cross) = (h as usize, w as usize);
        let lines = |seed, darker| Lines::new(&strip(w, h, seed, darker), axis, 0, count, cross);
        let (a, b, most) = (lines(1, 0), lines(2, darker), count);
        let search = Search { a, b, most };
        for overlap in 12..=most {
            let (score, (low, high)) = (search.score(overlap), search.bounds(overlap));
            assert!(low <= score && score <= high, "{low} {score} {high}");
            assert!(high - low < 1e-6);
        }
    }

    /// The second strip repeats the last 17 lines of the first one, so their score is 0.
    #[rstest]
    #[case(OverlapAxis::Vertical, (50, 40), (0, 23))]
    #[case(OverlapAxis::Horizontal, (40, 50), (23, 0))]
    fn the_shared_lines_are_found_along_both_axes(
        #[case] axis: OverlapAxis,
        #[case] (w, h): (u32, u32),
        #[case] (left, top): (u32, u32),
    ) {
        let scene = strip(w + left, h + top, 3, 0);
        let part = |x, y| image::imageops::crop_imm(&scene, x, y, w, h).to_image();
        let (a, b) = (part(0, 0), part(left, top));
        assert_eq!(search((&a, &b), axis, 12..=39, 50), (17, 0.0));
    }

    /// Two plain pages score the same for every overlap but for the rounding. The first of the smallest rounded scores
    /// wins, which is neither the last one nor one that the exact values alone would pick.
    #[test]
    fn the_first_of_equal_scores_wins() {
        let page = |green| RgbaImage::from_pixel(60, 100, image::Rgba([250, green, 250, 255]));
        let (a, b) = (page(251), page(250));
        let (overlap, _) = search((&a, &b), OverlapAxis::Vertical, 20..=60, 60);
        assert_eq!(overlap, 20);
    }

    /// The sum of differences does not fit in 32 bits, so it has to be taken in blocks.
    #[test]
    fn a_line_of_millions_of_samples_does_not_overflow() {
        let len = 3 << 20;
        let (a, b) = (vec![765; len], vec![0; len]);
        let count = len as u64;
        assert_eq!(distance(&a, &b, -765), (1530 * count, 0));
    }
}
