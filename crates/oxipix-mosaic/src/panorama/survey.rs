//! Whether two frames show the same thing all over the part that a map lays over each other. One look-alike does not
//! prove a map, but a printed character that only one of the frames shows disproves it. So the shared part is
//! covered without gaps, and ink of either frame counts.

use super::blocks::{Block, Comparison, inside};
use super::homography::apply;
use image::GrayImage;
use std::collections::BTreeSet;
use std::f64::consts::SQRT_2;

/// Correlation, relative to what the noise leaves possible, from which a square shows the same in both frames.
const ALIKE: f32 = 0.7;
/// Least variance that neighbouring pixels have in common, see [`Block::deviation`], in a square with dark print.
const DARK: f32 = 80.0;
/// The same for the faintest print that counts: light grey on white, or black in a deep shadow. What JPEG or a phone
/// makes of moderate noise stays below it.
pub(super) const FAINT: f32 = 16.0;
/// The pixels of print, as they were taken, deviate together at least this many times as much as each on its own. Noise
/// gets to 0.3 by chance.
const TOGETHER: f32 = 0.4;
/// What each pixel has on its own from here on is no noise but texture, and counts like print: a standard deviation of
/// 40 grey levels.
const TEXTURE: f32 = 1600.0;
/// Print with less than this part of what is usual in the shared part is left out when offsets are
/// compared: on ruled pages the faint edges of the lines look alike at many of them.
const BESIDE_PRINT: f32 = 0.3;
/// Pixels that a square may be off: paper is not perfectly flat.
const REACH: usize = 2;
/// The part of the variance that is not noise is taken to be at least this.
const LEAST_SIGNAL: f32 = 0.3;
/// Noise, as a standard deviation in grey levels, is taken to be at most this: a picture may be nothing but texture.
const MOST_NOISE: f32 = 20.0;

/// Variance of the part of a normal distribution within two deviations, relative to that of all of it.
const WITHIN_TWO: f64 = 0.774;
/// Times that differences beyond two deviations are left out of the noise.
const CLIPPINGS: usize = 12;

/// The variance of the noise of a pixel, from the quietest quarter of all differences across and down.
pub(super) fn noise_variance(picture: &GrayImage) -> f32 {
    // Two pixels apart the noise of a halved picture is independent.
    let lag = 2;
    let (raw, width) = (picture.as_raw(), picture.width().max(1) as usize);
    let mut counts = [0usize; 256];
    let mut count = |a: &[u8], b: &[u8]| {
        for (a, b) in a.iter().zip(b) {
            counts[usize::from(a.abs_diff(*b))] += 1;
        }
    };
    for row in raw.chunks_exact(width) {
        count(row, row.get(lag..).unwrap_or_default());
    }
    count(raw, raw.get(lag * width..).unwrap_or_default());
    let quarter = counts.iter().sum::<usize>().div_ceil(4);
    let mut below = 0;
    let level = counts.iter().position(|n| {
        below += n;
        below >= quarter
    });
    // A quarter of a normal distribution is within 0.3186 deviations. Where print covers much of the picture this is
    // too much, up to twice, so the differences beyond two deviations are left out until nothing changes.
    let mut square = ((level.unwrap_or(0) as f64 + 0.5) / 0.3186).powi(2);
    for _ in 0..CLIPPINGS {
        let within = || {
            (0u32..)
                .zip(&counts)
                .map(|(d, n)| (f64::from(d).powi(2), *n as f64))
        };
        let within = || within().filter(|(d, _)| *d <= 4.0 * square);
        let (sum, all) = within().fold((0.0, 0.0), |(s, a), (d, n)| (s + d * n, a + n));
        square = sum / f64::max(all, 1.0) / WITHIN_TWO;
    }
    (square as f32 / 2.0).min(MOST_NOISE.powi(2))
}

/// What the squares of the shared part say.
pub(super) struct Survey {
    side: usize,
    /// Middles of the squares with the same print in both frames, in the earlier one.
    pub(super) alike: Vec<(f64, f64)>,
    /// The variance that neighbouring pixels of these squares have in common.
    prints: Vec<f32>,
    /// Places in the lattice of the squares whose print differs or is in one frame only.
    pub(super) differ: BTreeSet<(usize, usize)>,
}

impl Survey {
    /// The part of the printed squares that look alike.
    pub(super) fn share(&self) -> f64 {
        let all = self.alike.len() + self.differ.len();
        self.alike.len() as f64 / all.max(1) as f64
    }

    /// What counts as print at the offsets that compete with this one: dark print, or fainter when most of what the
    /// frames share is faint.
    pub(super) fn telling(&self) -> f32 {
        let mut prints = self.prints.clone();
        prints.sort_by(f32::total_cmp);
        let usual = prints.get(prints.len() / 2);
        usual.map_or(DARK, |print| (BESIDE_PRINT * print).clamp(FAINT, DARK))
    }

    /// The most squares that differ side by side.
    pub(super) fn largest_difference(&self) -> usize {
        let mut open = self.differ.clone();
        let mut largest = 0;
        while let Some(first) = open.pop_first() {
            let (mut size, mut edge) = (0, vec![first]);
            while let Some((row, column)) = edge.pop() {
                size += 1;
                for near in 0..9 {
                    let next = (row + near / 3, column + near % 3);
                    let next = (next.0.wrapping_sub(1), next.1.wrapping_sub(1));
                    if open.remove(&next) {
                        edge.push(next);
                    }
                }
            }
            largest = largest.max(size);
        }
        largest
    }

    /// How far the squares that look alike reach in the direction in which they reach least: the side of an evenly
    /// filled strip with the same variance.
    pub(super) fn depth(&self) -> f64 {
        let n = self.alike.len().max(1) as f64;
        let mean = |of: &dyn Fn(&(f64, f64)) -> f64| self.alike.iter().map(of).sum::<f64>() / n;
        let (cx, cy) = (mean(&|p| p.0), mean(&|p| p.1));
        let xx = mean(&|p| (p.0 - cx).powi(2));
        let yy = mean(&|p| (p.1 - cy).powi(2));
        let xy = mean(&|p| (p.0 - cx) * (p.1 - cy));
        let least = (xx + yy) / 2.0 - ((xx - yy) / 2.0).hypot(xy);
        (12.0 * least.max(0.0)).sqrt() + self.side as f64
    }
}

/// What one square shows.
enum Finding {
    Nothing,
    /// The same print, and how much of it.
    Alike(f32),
    Different,
}

impl Comparison<'_> {
    /// Compares the square whose top left corner is `(left, top)`. Print is what neighbouring pixels have in common,
    /// from `ink` on and more than in blank paper near by. Noise is each pixel's own, so it needs no measure and may
    /// differ from place to place. But reducing or turning a frame spreads it, and sharp print gets as thin as a pixel:
    /// the two are told apart in the pixels that were taken.
    fn judge(&self, left: usize, top: usize, ink: f32) -> Finding {
        let (side, noise) = (self.side, [self.earlier.noise, self.later.noise]);
        let own: Vec<u8> = self.window(left, top).flatten().copied().collect();
        let blocks = [Block::new(&own), self.seen_later(left, top)];
        let middle = ((left + side / 2) as f64, (top + side / 2) as f64);
        let places = [
            (self.earlier, middle),
            (self.later, apply(&self.back, middle)),
        ];
        let print = blocks
            .iter()
            .zip(places)
            .filter_map(|(block, (frame, middle))| {
                let (together, alone) = block.deviation(side);
                let shared = || {
                    let (together, alone) = frame.deviation_as_taken(middle, side);
                    together >= TOGETHER * alone
                };
                let print = alone > TEXTURE
                    || (together >= ink.max(frame.blotches.faintest_print(middle)) && shared());
                print.then_some(together.max(alone))
            });
        let Some(print) = print.max_by(f32::total_cmp) else {
            return Finding::Nothing;
        };
        let signal = |(b, n): (&Block, f32)| {
            (1.0 - n * own.len() as f32 / b.energy.max(1.0)).max(LEAST_SIGNAL)
        };
        let possible: f32 = blocks.iter().zip(noise).map(signal).product();
        let enough = ALIKE * possible.sqrt();
        let n = 2 * REACH + 1;
        // The middle first: under a true map there is no need to look further.
        let alike = (0..n * n).map(|i| (i + n * n / 2) % (n * n)).any(|i| {
            let window = self.window(left + i % n - REACH, top + i / n - REACH);
            blocks[1].correlation(side, window) >= enough
        });
        let textured = || {
            let mut texture = blocks
                .iter()
                .zip(noise)
                .map(|(b, n)| b.texture(side) - 2.0 * n);
            texture.any(|t| t >= ink / 10.0)
        };
        match alike {
            false => Finding::Different,
            true if textured() => Finding::Alike(print),
            true => Finding::Nothing,
        }
    }

    /// The mean correlation of the squares around `middles` where they are.
    pub(super) fn likeness(&self, middles: &[(f64, f64)]) -> f32 {
        let corner = |v: f64| v as usize - self.side / 2;
        let one = |p: &(f64, f64)| {
            let (left, top) = (corner(p.0), corner(p.1));
            self.seen_later(left, top)
                .correlation(self.side, self.window(left, top))
        };
        middles.iter().map(one).sum::<f32>() / middles.len().max(1) as f32
    }

    /// Compares the frames in squares, half a square apart, all over the shared part. Squares with less print than
    /// `ink` say nothing.
    pub(super) fn survey(&self, ink: f32) -> Survey {
        let (w, h) = self.earlier.picture.dimensions();
        let (half, later) = (self.side / 2, self.later.picture.dimensions());
        // The later frame may be turned: a corner of the square that is outside it would be black there.
        let shown = |(row, column): &(usize, usize)| {
            let p = ((column * half) as f64, (row * half) as f64);
            inside(p, (w, h), (half + REACH) as f64)
                && inside(apply(&self.back, p), later, half as f64 * SQRT_2)
        };
        let (rows, columns) = (h as usize / half, w as usize / half);
        let lattice = (0..rows * columns).map(|i| (i / columns, i % columns));
        let mut result = Survey {
            side: self.side,
            alike: Vec::new(),
            prints: Vec::new(),
            differ: BTreeSet::new(),
        };
        for (row, column) in lattice.filter(shown) {
            match self.judge((column - 1) * half, (row - 1) * half, ink) {
                Finding::Nothing => (),
                Finding::Alike(print) => {
                    let middle = ((column * half) as f64, (row * half) as f64);
                    result.alike.push(middle);
                    result.prints.push(print);
                }
                Finding::Different => {
                    result.differ.insert((row, column));
                }
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::super::blotches::Blotches;
    use super::super::features::Frame;
    use super::super::homography::IDENTITY;
    use super::*;
    use oxipix_core::testing::noise;
    use oxipix_imgproc::blur::gaussian_blur;
    use oxipix_imgproc::pyramid::pyr_down;
    use rstest::rstest;

    /// Paper with noise of a standard deviation of about 10, half of it covered by dark print.
    fn noisy_page() -> GrayImage {
        let grain = [1, 2, 3, 4].map(|seed| noise(400, 300, seed));
        GrayImage::from_fn(400, 300, |x, y| {
            let paper = if x % 24 < 12 { 40 } else { 160 };
            // Four even deviates from 0 to 17 make nearly a normal one.
            let sum: u8 = grain.iter().map(|g| g.get_pixel(x, y).0[0] / 15).sum();
            image::Luma([paper + sum])
        })
    }

    fn assert_near(found: f32, expected: f32) {
        assert!(
            (0.7..1.4).contains(&(found / expected)),
            "{found} instead of {expected}"
        );
    }

    /// An even deviate from 0 to 17 has a variance of 24 to 27. Halving weighs 25 pixels: 7.5 % of the variance is
    /// left.
    #[rstest]
    #[case::as_taken(false, 100.0)]
    #[case::halved(true, 7.5)]
    fn noise_is_measured_beside_print(#[case] halved: bool, #[case] variance: f32) {
        let page = match halved {
            true => pyr_down(&noisy_page()),
            false => noisy_page(),
        };
        assert_near(noise_variance(&page), variance);
    }

    #[test]
    fn noise_has_a_limit_and_a_clean_picture_has_none() {
        let limit = MOST_NOISE * MOST_NOISE;
        assert_eq!(noise_variance(&noise(200, 150, 5)), limit);
        let clean = |w, h| GrayImage::from_pixel(w, h, image::Luma([7]));
        assert_eq!(noise_variance(&clean(9, 9)), 0.0);
        assert_eq!(noise_variance(&clean(1, 2)), 0.0);
    }

    /// `taken`, compared as it is or halved.
    fn frame(taken: GrayImage, halved: bool) -> Frame {
        let (picture, shrink) = match halved {
            true => (pyr_down(&taken), 2.0),
            false => (taken.clone(), 1.0),
        };
        Frame {
            noise: noise_variance(&picture),
            blotches: Blotches::new(&picture),
            picture,
            taken,
            shrink,
            points: Vec::new(),
            descriptors: Vec::new(),
        }
    }

    /// Paper that is `light` in the left third, noise of a standard deviation of about 10 times `strength` by level,
    /// and, if asked for, a word in light grey in the noisy part.
    fn paper(light: u8, strength: fn(u8) -> f32, word: bool, seeds: [u32; 4]) -> GrayImage {
        let grain = seeds.map(|seed| noise(600, 400, seed));
        GrayImage::from_fn(600, 400, |x, y| {
            let stroke = word && (400..460).contains(&x) && (200..220).contains(&y) && x % 8 < 3;
            let level = match (x < 200, stroke) {
                (true, _) => light,
                (false, true) => 150,
                (false, false) => 190,
            };
            let sum: f32 = grain
                .iter()
                .map(|g| f32::from(g.get_pixel(x, y).0[0]) / 15.0 - 8.5)
                .sum();
            image::Luma([(f32::from(level) + strength(level) * sum) as u8])
        })
    }

    /// The noise of a photo is seldom the same all over. Where it is stronger than in the quietest part it is still
    /// not print, and print in it is still seen.
    #[rstest]
    #[case::even(190, |_| 1.0, false)]
    #[case::overexposed_in_part(255, |level| f32::from(u8::from(level < 250)), false)]
    #[case::on_a_dark_table(12, |level| f32::from(level) / 190.0, false)]
    #[case::brightened_by_a_filter(90, |level| if level < 100 { 1.5 } else { 0.3 }, false)]
    #[case::halved(255, |level| f32::from(u8::from(level < 250)), true)]
    #[case::halved_and_brightened(90, |level| if level < 100 { 3.0 } else { 0.3 }, true)]
    fn only_print_counts_however_uneven_the_noise_is(
        #[case] light: u8,
        #[case] strength: fn(u8) -> f32,
        #[case] halved: bool,
    ) {
        let take = |word, seeds| frame(paper(light, strength, word, seeds), halved);
        let blank = take(false, [1, 2, 3, 4]);
        let survey = |later: &Frame| {
            let compared = Comparison::new(&blank, later, &IDENTITY).unwrap();
            compared.fine().survey(FAINT)
        };
        // The edge between the two parts is in both frames.
        assert!(survey(&take(false, [5, 6, 7, 8])).differ.is_empty());
        let word = survey(&take(true, [5, 6, 7, 8])).largest_difference();
        assert!(word > 5, "{word} squares");
    }

    /// Sharpened strokes of two pixels are one pixel wide in the halved frame, and there as thin as noise.
    #[test]
    fn small_sharp_print_counts_in_a_reduced_frame() {
        let take = |word: bool| {
            let grain = noise(600, 400, 9);
            let photo = GrayImage::from_fn(600, 400, |x, y| {
                let word = word && (200..260).contains(&x) && (200..220).contains(&y);
                let level = match (word, x % 4) {
                    (true, 0 | 1) => 90,
                    (true, _) => 240,
                    (false, _) => 200,
                };
                image::Luma([level + grain.get_pixel(x, y).0[0] / 32])
            });
            frame(photo, true)
        };
        let (blank, printed) = (take(false), take(true));
        for (earlier, later) in [(&blank, &printed), (&printed, &blank)] {
            let compared = Comparison::new(earlier, later, &IDENTITY).unwrap();
            let word = compared.fine().survey(FAINT).largest_difference();
            assert!(word > 5, "{word} squares");
        }
    }

    /// Neighbours share the blotches that a phone makes of the noise of poor light.
    #[test]
    fn blotches_are_not_print() {
        let [earlier, later] = [3, 4].map(|seed| {
            let mut blotches = gaussian_blur(&noise(600, 400, seed), 1.5);
            for p in blotches.pixels_mut() {
                p.0[0] = (150.0 + 0.29 * f32::from(p.0[0])) as u8;
            }
            frame(blotches, false)
        });
        let compared = Comparison::new(&earlier, &later, &IDENTITY).unwrap();
        let differs = compared.fine().survey(FAINT).largest_difference();
        assert!(differs <= 3, "{differs} squares");
    }

    /// Reading a frame between its pixels makes neighbours share their noise.
    #[test]
    fn strong_noise_in_a_turned_frame_is_not_print() {
        let [earlier, later] = [[1, 2, 3, 4], [5, 6, 7, 8]]
            .map(|seeds| frame(paper(190, |_| 2.0, false, seeds), false));
        let (sin, cos) = 0.1f64.sin_cos();
        let turned = [cos, -sin, 60.0, sin, cos, 40.0, 0.0, 0.0, 1.0];
        let compared = Comparison::new(&earlier, &later, &turned).unwrap();
        assert!(compared.fine().survey(FAINT).differ.is_empty());
    }

    #[test]
    fn a_turned_frame_shows_nothing_beyond_its_edge() {
        let blank = frame(GrayImage::from_pixel(300, 300, image::Luma([200])), false);
        let (sin, cos) = 0.1f64.sin_cos();
        let turned = [cos, -sin, 60.0, sin, cos, 40.0, 0.0, 0.0, 1.0];
        let compared = Comparison::new(&blank, &blank, &turned).unwrap();
        assert!(compared.fine().survey(FAINT).differ.is_empty());
    }

    /// Else a faint page of rows that repeat has no print at the other offsets, and the first one found is taken.
    #[test]
    fn faint_print_counts_at_other_offsets_when_the_page_is_faint() {
        let telling = |prints: &[f32]| {
            let survey = Survey {
                side: 16,
                alike: Vec::new(),
                prints: prints.to_vec(),
                differ: BTreeSet::new(),
            };
            survey.telling()
        };
        assert_eq!(telling(&[3000.0, 40.0, 2000.0]), DARK);
        assert_eq!(telling(&[200.0, 100.0, 5000.0]), BESIDE_PRINT * 200.0);
        assert_eq!(telling(&[30.0, 40.0, 50.0]), FAINT);
        assert_eq!(telling(&[]), DARK);
    }

    #[test]
    fn squares_touch_at_edges_and_corners_and_depth_is_that_of_the_strip() {
        let turned =
            |along: f64, across: f64| (0.8 * along - 0.6 * across, 0.6 * along + 0.8 * across);
        let strip =
            (0..100 * 11).map(|i| turned(f64::from(i % 100) * 8.0, f64::from(i / 100) * 8.0));
        let survey = Survey {
            side: 16,
            alike: strip.collect(),
            prints: Vec::new(),
            differ: [(0, 0), (1, 1), (1, 2), (0, 4), (5, 5), (6, 4)].into(),
        };
        assert_eq!(survey.largest_difference(), 3);
        assert!((survey.depth() - 104.0).abs() < 4.0, "{}", survey.depth());
        assert!((survey.share() - 1100.0 / 1106.0).abs() < 1e-9);
    }
}
