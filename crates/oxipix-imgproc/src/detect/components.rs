//! Connected components with statistics (`connectedComponentsWithStats`).
//!
//! The picture is scanned one row at a time and split into horizontal runs of foreground pixels. A run is
//! joined with the runs of the row above that touch it, using a union-find over run numbers whose root is
//! always the earliest run, so no pixel is looked at twice while labelling. Labels are then numbered in
//! raster order of the first pixel of each component (the order OpenCV uses) while the runs are written
//! out with one `fill` each and the statistics are added up per run. Every non-zero pixel is foreground.
//!
//! With `parallel`, bands of rows are split into runs and joined on their own, then the runs on both sides of each
//! border between two bands are joined; the labels are written in bands too. The root of a set is its earliest run
//! whatever the order of the joins, so the result does not depend on the number of threads.

use crate::bands::filled_cells;
use crate::rows::map_row_bands;
use image::GrayImage;
use std::ops::Range;

/// Which neighbours of a pixel belong to the same component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connectivity {
    /// Left, right, up and down neighbours only.
    Four,
    /// The four above plus the four diagonal neighbours.
    Eight,
}

impl Connectivity {
    /// Columns by which two runs on adjacent rows may be apart and still touch.
    fn slack(self) -> u32 {
        match self {
            Self::Four => 0,
            Self::Eight => 1,
        }
    }
}

/// Size and position of one component.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::components::{connected_components_with_stats, Connectivity};
///
/// let mut img = GrayImage::new(6, 4);
/// for (x, y) in [(1, 1), (2, 1), (1, 2), (2, 2)] {
///     img.put_pixel(x, y, Luma([255]));
/// }
/// let (_, stats) = connected_components_with_stats(&img, Connectivity::Eight);
/// assert_eq!(stats[0].bbox, (1, 1, 2, 2));
/// assert_eq!(stats[0].area, 4);
/// assert_eq!(stats[0].centroid, (1.5, 1.5));
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComponentStats {
    /// Bounding box as `(left, top, width, height)` in pixels.
    pub bbox: (u32, u32, u32, u32),
    /// Number of foreground pixels.
    pub area: u32,
    /// Mean pixel position `(x, y)`, where the centre of pixel `(0, 0)` is `(0.0, 0.0)`.
    pub centroid: (f32, f32),
}

/// A horizontal stretch of foreground pixels `x0..x1` on row `y`.
struct Run {
    y: u32,
    x0: u32,
    x1: u32,
}

/// Running totals of one component while its runs are visited.
struct Accumulator {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
    area: u64,
    sum_x: u64,
    sum_y: u64,
}

impl Accumulator {
    fn new(run: &Run) -> Self {
        Self {
            left: run.x0,
            top: run.y,
            right: run.x1,
            bottom: run.y + 1,
            area: 0,
            sum_x: 0,
            sum_y: 0,
        }
    }

    fn add(&mut self, run: &Run) {
        let len = u64::from(run.x1 - run.x0);
        self.left = self.left.min(run.x0);
        self.right = self.right.max(run.x1);
        self.bottom = run.y + 1;
        self.area += len;
        // `(x0 + x1 - 1)` and `len` have opposite parity, so the product is even.
        self.sum_x += u64::from(run.x0 + run.x1 - 1) * len / 2;
        self.sum_y += u64::from(run.y) * len;
    }

    fn finish(&self) -> ComponentStats {
        let area = self.area as f64;
        ComponentStats {
            bbox: (
                self.left,
                self.top,
                self.right - self.left,
                self.bottom - self.top,
            ),
            area: self.area as u32,
            centroid: (
                (self.sum_x as f64 / area) as f32,
                (self.sum_y as f64 / area) as f32,
            ),
        }
    }
}

/// A bit for every byte of `bytes` that is not zero, the first byte in the lowest bit.
#[inline(always)]
fn nonzero_bits(bytes: &[u8; 8]) -> u64 {
    const LOW: u64 = 0x7f7f_7f7f_7f7f_7f7f;
    let bytes = u64::from_le_bytes(*bytes);
    // The top bit of each byte says whether the byte is not zero; no sum carries into the next byte.
    let tops = (((bytes & LOW) + LOW) | bytes) & !LOW;
    // The product puts the bit of byte `i` at `56 + i`.
    (tops >> 7).wrapping_mul(0x0102_0408_1020_4080) >> 56
}

/// Sets bit `i` of `bits` for every non-zero byte `i` of `row`, 64 bytes per word. At least one zero bit follows the bits
/// of the row, so every run of ones has an end.
fn foreground_bits(row: &[u8], bits: &mut Vec<u64>) {
    bits.clear();
    let (words, rest) = row.as_chunks::<64>();
    let word = |bytes: &[u8; 64]| {
        let (eights, _) = bytes.as_chunks::<8>();
        let parts = (0..).step_by(8).zip(eights);
        parts.fold(0, |word, (at, eight)| word | (nonzero_bits(eight) << at))
    };
    bits.extend(words.iter().map(word));
    let mut last = [0; 64];
    last[..rest.len()].copy_from_slice(rest);
    bits.push(word(&last));
}

/// Appends the runs of non-zero pixels of `row` (row number `y`) to `runs`.
///
/// The row is first reduced to a bit per pixel; the edges between background and foreground are then the
/// set bits of `bits ^ (bits << 1)`, taken in turn with `trailing_zeros`, so the cost follows the number of
/// runs and not the number of pixels, and random pictures do not cost a branch misprediction per pixel.
fn push_runs(row: &[u8], y: u32, bits: &mut Vec<u64>, runs: &mut Vec<Run>) {
    foreground_bits(row, bits);
    let (mut open, mut carry) = (None, 0u64);
    for (w, &word) in bits.iter().enumerate() {
        let mut edges = word ^ ((word << 1) | carry);
        carry = word >> 63;
        while edges != 0 {
            let x = (w * 64) as u32 + edges.trailing_zeros();
            edges &= edges - 1;
            match open.take() {
                None => open = Some(x),
                Some(x0) => runs.push(Run { y, x0, x1: x }),
            }
        }
    }
}

/// Root of the set holding `i`, shortening the path as it goes (path halving).
fn find(parent: &mut [u32], mut i: u32) -> u32 {
    while parent[i as usize] != i {
        let grand = parent[parent[i as usize] as usize];
        parent[i as usize] = grand;
        i = grand;
    }
    i
}

/// Joins the sets of `a` and `b`; the smaller root wins, so a root is always its set's earliest run.
fn union(parent: &mut [u32], a: u32, b: u32) {
    let (ra, rb) = (find(parent, a), find(parent, b));
    parent[ra.max(rb) as usize] = ra.min(rb);
}

/// Joins every run of the row `cur` with the runs of the row `prev` that touch it.
fn link_rows(runs: &[Run], parent: &mut [u32], prev: Range<usize>, cur: Range<usize>, slack: u32) {
    let mut first = prev.start;
    for c in cur {
        let run = &runs[c];
        while first < prev.end && runs[first].x1 + slack <= run.x0 {
            first += 1;
        }
        let touching = runs[first..prev.end]
            .iter()
            .take_while(|p| p.x0 < run.x1 + slack)
            .count();
        for q in first..first + touching {
            union(parent, c as u32, q as u32);
        }
    }
}

/// The runs of some rows, and for each run another one of its set, as in [`find`].
#[derive(Default)]
struct Labelled {
    runs: Vec<Run>,
    parent: Vec<u32>,
}

impl Labelled {
    /// The runs of row `y`.
    fn row(&self, y: u32) -> Range<usize> {
        let before = |y: u32| self.runs.partition_point(|run| run.y < y);
        before(y)..before(y + 1)
    }

    /// Splits the rows `rows` of the picture into runs and joins the runs that touch.
    fn of_rows(image: &GrayImage, rows: Range<usize>, slack: u32) -> Self {
        let width = image.width() as usize;
        let mut this = Self::default();
        let (mut prev, mut bits) = (0..0, Vec::new());
        for y in rows {
            let start = this.runs.len();
            let row = &image.as_raw()[y * width..][..width];
            push_runs(row, y as u32, &mut bits, &mut this.runs);
            let cur = start..this.runs.len();
            this.parent.extend(start as u32..cur.end as u32);
            link_rows(&this.runs, &mut this.parent, prev, cur.clone(), slack);
            prev = cur;
        }
        this
    }

    /// Adds the runs of the rows below these.
    fn append(&mut self, below: Self, slack: u32) {
        let Some(y) = below.runs.first().map(|run| run.y) else {
            return;
        };
        let offset = self.runs.len();
        self.runs.extend(below.runs);
        self.parent
            .extend(below.parent.iter().map(|run| run + offset as u32));
        // There is a row above: `below` are not the first rows of the picture.
        let (prev, cur) = (self.row(y - 1), self.row(y));
        link_rows(&self.runs, &mut self.parent, prev, cur, slack);
    }
}

/// Splits the picture into runs and joins the runs that touch.
fn label_runs(image: &GrayImage, connectivity: Connectivity) -> Labelled {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let slack = connectivity.slack();
    let bands = map_row_bands(0..height, width, |rows| {
        Labelled::of_rows(image, rows, slack)
    });
    join_bands(bands, slack)
}

/// The runs of all `bands`, which follow each other from the top of the picture.
fn join_bands(bands: Vec<Labelled>, slack: u32) -> Labelled {
    let mut bands = bands.into_iter();
    let mut all = bands.next().unwrap_or_default();
    bands.for_each(|band| all.append(band, slack));
    all
}

/// Labels the connected components of the non-zero pixels of `image` and measures each one.
///
/// Returns `(labels, stats)`. `labels` has one entry per pixel in row-major order: `0` is background and
/// components are numbered `1, 2, ...` in raster order of their first pixel. `stats[i]` describes label
/// `i + 1`; unlike OpenCV the background gets no entry. This matches
/// `cv::connectedComponentsWithStats` apart from that offset.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::components::{connected_components_with_stats, Connectivity};
///
/// // Two pixels that only touch at a corner.
/// let mut img = GrayImage::new(3, 2);
/// img.put_pixel(0, 0, Luma([255]));
/// img.put_pixel(1, 1, Luma([255]));
///
/// let (labels, stats) = connected_components_with_stats(&img, Connectivity::Four);
/// assert_eq!(labels, [1, 0, 0, 0, 2, 0]);
/// assert_eq!(stats.len(), 2);
///
/// let (labels, stats) = connected_components_with_stats(&img, Connectivity::Eight);
/// assert_eq!(labels, [1, 0, 0, 0, 1, 0]);
/// assert_eq!(stats[0].area, 2);
/// ```
#[must_use]
pub fn connected_components_with_stats(
    image: &GrayImage,
    connectivity: Connectivity,
) -> (Vec<u32>, Vec<ComponentStats>) {
    let (width, height) = (image.width() as usize, image.height() as usize);
    if width == 0 || height == 0 {
        return (Vec::new(), Vec::new());
    }
    let Labelled { runs, mut parent } = label_runs(image, connectivity);
    let mut label_of_run = vec![0u32; runs.len()];
    let mut totals: Vec<Accumulator> = Vec::new();
    for (i, run) in runs.iter().enumerate() {
        let root = find(&mut parent, i as u32) as usize;
        if root == i {
            totals.push(Accumulator::new(run));
            label_of_run[i] = totals.len() as u32;
        } else {
            label_of_run[i] = label_of_run[root];
        }
        totals[label_of_run[i] as usize - 1].add(run);
    }
    let labels = filled_cells(width * height, width, |first, band| {
        let from = runs.partition_point(|run| (run.y as usize) < first);
        let to = runs.partition_point(|run| (run.y as usize) < first + band.len() / width);
        for (run, &label) in runs[from..to].iter().zip(&label_of_run[from..to]) {
            let row = &mut band[(run.y as usize - first) * width..][..width];
            row[run.x0 as usize..run.x1 as usize].fill(label);
        }
    });
    (labels, totals.iter().map(Accumulator::finish).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::Luma;
    use imageproc::region_labelling::{Connectivity as Reference, connected_components};
    use rstest::rstest;

    /// A picture from rows of `#` (foreground) and `.` (background).
    fn picture(rows: &[&str]) -> GrayImage {
        let mut img = GrayImage::new(rows[0].len() as u32, rows.len() as u32);
        for (y, row) in rows.iter().enumerate() {
            for (x, c) in row.bytes().enumerate() {
                img.put_pixel(x as u32, y as u32, Luma([if c == b'#' { 255 } else { 0 }]));
            }
        }
        img
    }

    #[rstest]
    #[case::four(Connectivity::Four, 2)]
    #[case::eight(Connectivity::Eight, 1)]
    fn diagonal_pixels_join_only_with_eight_connectivity(
        #[case] connectivity: Connectivity,
        #[case] components: usize,
    ) {
        let img = picture(&["#..", ".#.", "..."]);
        assert_eq!(
            connected_components_with_stats(&img, connectivity).1.len(),
            components
        );
    }

    #[rstest]
    #[case::four(Connectivity::Four)]
    #[case::eight(Connectivity::Eight)]
    fn runs_that_meet_on_a_later_row_share_one_label(#[case] connectivity: Connectivity) {
        let img = picture(&["#.#", "#.#", "###"]);
        let (labels, stats) = connected_components_with_stats(&img, connectivity);
        assert_eq!(labels, [1, 0, 1, 1, 0, 1, 1, 1, 1]);
        assert_eq!(stats.len(), 1);
        assert_eq!(stats[0].area, 7);
        assert_eq!(stats[0].bbox, (0, 0, 3, 3));
    }

    #[test]
    fn labels_follow_raster_order_of_the_first_pixel() {
        let img = picture(&["..#.#", "#....", "..#.#"]);
        let (labels, _) = connected_components_with_stats(&img, Connectivity::Four);
        assert_eq!(labels, [0, 0, 1, 0, 2, 3, 0, 0, 0, 0, 0, 0, 4, 0, 5]);
    }

    #[test]
    fn stats_of_a_rectangle_and_a_single_pixel() {
        let img = picture(&["......", ".###..", ".###.#", "......"]);
        let (_, stats) = connected_components_with_stats(&img, Connectivity::Eight);
        assert_eq!(
            stats,
            [
                ComponentStats {
                    bbox: (1, 1, 3, 2),
                    area: 6,
                    centroid: (2.0, 1.5)
                },
                ComponentStats {
                    bbox: (5, 2, 1, 1),
                    area: 1,
                    centroid: (5.0, 2.0)
                },
            ]
        );
    }

    #[rstest]
    #[case::empty(GrayImage::new(0, 0), 0)]
    #[case::no_rows(GrayImage::new(4, 0), 0)]
    #[case::no_columns(GrayImage::new(0, 4), 0)]
    #[case::background(GrayImage::new(5, 3), 0)]
    #[case::foreground(GrayImage::from_pixel(5, 3, Luma([7])), 1)]
    fn degenerate_pictures(#[case] img: GrayImage, #[case] components: usize) {
        let (labels, stats) = connected_components_with_stats(&img, Connectivity::Eight);
        assert_eq!(stats.len(), components);
        assert_eq!(labels.len(), (img.width() * img.height()) as usize);
        assert!(labels.iter().all(|&l| l as usize <= components));
    }

    #[rstest]
    #[case::just_under_a_word(63)]
    #[case::one_word(64)]
    #[case::just_over_a_word(65)]
    #[case::two_words(128)]
    #[case::two_words_and_a_pixel(129)]
    fn runs_survive_word_boundaries(
        #[values(1, 2, 3, 70)] period: u32,
        #[case] width: u32,
        #[values(0, 1, 5)] offset: u32,
    ) {
        let img = GrayImage::from_fn(width, 1, |x, _| {
            Luma([if (x + offset) % period.max(2) < period.div_ceil(2) {
                255
            } else {
                0
            }])
        });
        let row = img.as_raw();
        let mut expected = Vec::new();
        let mut count = 0;
        for (i, &v) in row.iter().enumerate() {
            let starts = v != 0 && (i == 0 || row[i - 1] == 0);
            count += u32::from(starts);
            expected.push(if v == 0 { 0 } else { count });
        }
        let (labels, stats) = connected_components_with_stats(&img, Connectivity::Four);
        assert_eq!(labels, expected);
        assert_eq!(stats.len() as u32, count);
    }

    /// Eight pixels are tested in one word: neither the value nor the place of a pixel may matter.
    #[test]
    fn every_value_but_zero_is_foreground_at_every_place_of_a_word() {
        for (value, place) in (1..=255).flat_map(|value| (0..8).map(move |place| (value, place))) {
            let mut bytes = [0; 8];
            bytes[place] = value;
            assert_eq!(nonzero_bits(&bytes), 1 << place, "{value} at {place}");
            let around = bytes.map(|byte| if byte == 0 { value } else { 0 });
            assert_eq!(
                nonzero_bits(&around),
                0xff ^ (1 << place),
                "{value} not at {place}"
            );
        }
    }

    #[test]
    fn a_full_row_is_one_run_whatever_its_width() {
        for width in [1, 63, 64, 65, 128, 200] {
            let img = GrayImage::from_pixel(width, 2, Luma([255]));
            let (_, stats) = connected_components_with_stats(&img, Connectivity::Four);
            assert_eq!(stats.len(), 1, "width {width}");
            assert_eq!(stats[0].bbox, (0, 0, width, 2), "width {width}");
        }
    }

    /// Labels renumbered in raster order of first appearance, with `0` kept for the background.
    fn canonical(labels: impl Iterator<Item = u32>) -> Vec<u32> {
        let mut seen = std::collections::HashMap::new();
        labels
            .map(|l| {
                if l == 0 {
                    return 0;
                }
                let next = seen.len() as u32 + 1;
                *seen.entry(l).or_insert(next)
            })
            .collect()
    }

    #[rstest]
    #[case::sparse_four(Connectivity::Four, Reference::Four, 200)]
    #[case::sparse_eight(Connectivity::Eight, Reference::Eight, 200)]
    #[case::dense_four(Connectivity::Four, Reference::Four, 110)]
    #[case::dense_eight(Connectivity::Eight, Reference::Eight, 110)]
    fn labels_match_imageproc_on_noise(
        #[case] ours: Connectivity,
        #[case] theirs: Reference,
        #[case] threshold: u8,
    ) {
        for seed in 1..=6 {
            let img = crate::threshold::threshold_binary(&noise(61, 47, seed), threshold);
            let expected = connected_components(&img, theirs, Luma([0]));
            let (labels, stats) = connected_components_with_stats(&img, ours);
            assert_eq!(
                canonical(labels.iter().copied()),
                canonical(expected.pixels().map(|p| p.0[0])),
                "seed {seed}"
            );
            assert_eq!(
                stats.iter().map(|s| u64::from(s.area)).sum::<u64>(),
                img.pixels().filter(|p| p.0[0] != 0).count() as u64
            );
        }
    }

    /// Teeth that only meet in the last row, or a serpentine, so that sets are joined across every border of the bands.
    #[rstest]
    #[case::comb(|x, y| x % 2 == 0 || y == 46)]
    #[case::comb_upside_down(|x, y| x % 2 == 0 || y == 0)]
    #[case::serpentine(|x, y| y % 2 == 0 || x == if y % 4 == 1 { 60 } else { 0 })]
    #[case::diagonals(|x, y| (x + y) % 5 == 0)]
    #[case::empty_bands(|x, y| y % 20 == 3 && x % 7 != 0)]
    #[case::nothing_above(|_, y| y > 40)]
    #[case::noise(|x, y| (x * 7919 + y * 104_729) % 13 < 6)]
    fn bands_give_the_labels_of_one_pass(
        #[case] foreground: fn(u32, u32) -> bool,
        #[values(Connectivity::Four, Connectivity::Eight)] connectivity: Connectivity,
    ) {
        let img = GrayImage::from_fn(61, 47, |x, y| Luma([u8::from(foreground(x, y))]));
        let run = |min| {
            crate::rows::with_min_elements(min, || {
                connected_components_with_stats(&img, connectivity)
            })
        };
        assert_eq!(run(0), run(usize::MAX));
        // Without `parallel` there is only one band above.
        let roots = |rows: usize| -> Vec<(u32, u32, u32, u32)> {
            let slack = connectivity.slack();
            let bands = (0..47).step_by(rows);
            let bands = bands.map(|y| Labelled::of_rows(&img, y..(y + rows).min(47), slack));
            let Labelled { runs, mut parent } = join_bands(bands.collect(), slack);
            let numbered = (0..).zip(&runs);
            numbered
                .map(|(i, run)| (run.y, run.x0, run.x1, find(&mut parent, i)))
                .collect()
        };
        for rows in [1, 2, 9, 46] {
            assert_eq!(roots(rows), roots(47), "bands of {rows} rows");
        }
    }

    #[test]
    fn stats_equal_a_pixel_by_pixel_recount() {
        let img = crate::threshold::threshold_binary(&noise(53, 41, 9), 150);
        let (labels, stats) = connected_components_with_stats(&img, Connectivity::Eight);
        for (i, s) in stats.iter().enumerate() {
            let label = i as u32 + 1;
            let points: Vec<(u32, u32)> = labels
                .iter()
                .enumerate()
                .filter(|&(_, &l)| l == label)
                .map(|(p, _)| (p as u32 % 53, p as u32 / 53))
                .collect();
            let (left, right) = (
                points.iter().map(|p| p.0).min().unwrap(),
                points.iter().map(|p| p.0).max().unwrap(),
            );
            let (top, bottom) = (
                points.iter().map(|p| p.1).min().unwrap(),
                points.iter().map(|p| p.1).max().unwrap(),
            );
            let n = points.len() as f32;
            assert_eq!(s.area as usize, points.len());
            assert_eq!(s.bbox, (left, top, right - left + 1, bottom - top + 1));
            let cx = points.iter().map(|p| p.0 as f32).sum::<f32>() / n;
            let cy = points.iter().map(|p| p.1 as f32).sum::<f32>() / n;
            assert!((s.centroid.0 - cx).abs() < 1e-3 && (s.centroid.1 - cy).abs() < 1e-3);
        }
    }
}
