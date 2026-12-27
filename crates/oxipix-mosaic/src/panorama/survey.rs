//! Whether two frames show the same thing all over the part that a map lays over each other. One look-alike does not
//! prove a map, but a printed character that only one of the frames shows disproves it. So the shared part is
//! covered without gaps, and ink of either frame counts.

use super::blocks::{Block, Comparison, inside};
use super::homography::apply;
use image::GrayImage;
use std::collections::BTreeSet;

/// Correlation, relative to what the noise leaves possible, from which a square shows the same in both frames.
const ALIKE: f32 = 0.7;
/// Least mean squared grey level step of a square with ink, less that of the noise.
const INK: f32 = 150.0;
/// Pixels that a square may be off: paper is not perfectly flat.
const REACH: usize = 2;
/// The part of the variance that is not noise is taken to be at least this.
const LEAST_SIGNAL: f32 = 0.3;
/// Noise, as a standard deviation in grey levels, is taken to be at most this: a picture may be nothing but texture.
const MOST_NOISE: f32 = 20.0;

/// The variance of the noise of a picture, from the quietest quarter of its second differences.
pub(super) fn noise_variance(picture: &GrayImage) -> f32 {
    let width = picture.width() as usize;
    let mut counts = [0usize; 2048];
    let rows: Vec<&[u8]> = picture.as_raw().chunks_exact(width.max(1)).collect();
    for three in rows.windows(3) {
        for x in 1..width.saturating_sub(1) {
            let across =
                |row: &[u8]| i32::from(row[x - 1]) - 2 * i32::from(row[x]) + i32::from(row[x + 1]);
            let second = across(three[0]) - 2 * across(three[1]) + across(three[2]);
            counts[second.unsigned_abs() as usize] += 1;
        }
    }
    let quarter = counts.iter().sum::<usize>() / 4;
    let mut below = 0;
    let level = counts.iter().position(|n| {
        below += n;
        below > quarter
    });
    // A quarter of a normal distribution is within 0.3186 deviations, and the filter multiplies the deviation by 6.
    (level.unwrap_or(0) as f32 / (6.0 * 0.3186))
        .min(MOST_NOISE)
        .powi(2)
}

/// What the squares of the shared part say.
pub(super) struct Survey {
    side: usize,
    /// Middles of the squares with the same print in both frames, in the earlier one.
    pub(super) alike: Vec<(f64, f64)>,
    /// Places in the lattice of the squares whose print differs or is in one frame only.
    pub(super) differ: BTreeSet<(usize, usize)>,
}

impl Survey {
    /// The part of the printed squares that look alike.
    pub(super) fn share(&self) -> f64 {
        let all = self.alike.len() + self.differ.len();
        self.alike.len() as f64 / all.max(1) as f64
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
    Alike,
    Different,
}

impl Comparison<'_> {
    /// Compares the square whose top left corner is `(left, top)`.
    fn judge(&self, left: usize, top: usize) -> Finding {
        let (side, noise) = (self.side, [self.earlier.noise, self.later.noise]);
        let own: Vec<u8> = self.window(left, top).flatten().copied().collect();
        let blocks = [Block::new(&own), self.seen_later(left, top)];
        let mut steps = blocks
            .iter()
            .zip(noise)
            .map(|(b, n)| b.steps(side) - 4.0 * n);
        if steps.all(|s| s < INK) {
            return Finding::Nothing;
        }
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
            texture.any(|t| t >= INK / 10.0)
        };
        match alike {
            false => Finding::Different,
            true if textured() => Finding::Alike,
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

    /// Compares the frames in squares, half a square apart, all over the shared part.
    pub(super) fn survey(&self) -> Survey {
        let (w, h) = self.earlier.picture.dimensions();
        let (half, later) = (self.side / 2, self.later.picture.dimensions());
        let shown = |(row, column): &(usize, usize)| {
            let p = ((column * half) as f64, (row * half) as f64);
            inside(p, (w, h), (half + REACH) as f64)
                && inside(apply(&self.back, p), later, half as f64)
        };
        let (rows, columns) = (h as usize / half, w as usize / half);
        let lattice = (0..rows * columns).map(|i| (i / columns, i % columns));
        let mut result = Survey {
            side: self.side,
            alike: Vec::new(),
            differ: BTreeSet::new(),
        };
        for (row, column) in lattice.filter(shown) {
            match self.judge((column - 1) * half, (row - 1) * half) {
                Finding::Nothing => (),
                Finding::Alike => result
                    .alike
                    .push(((column * half) as f64, (row * half) as f64)),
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
    use super::*;
    use oxipix_core::testing::noise;

    #[test]
    fn noise_is_measured_beside_print_and_never_exceeds_the_limit() {
        // Even noise from 0 to 15 has a variance of 21.3; a third of the picture is dark print.
        let grain = noise(200, 150, 5);
        let picture = GrayImage::from_fn(200, 150, |x, y| {
            let paper = if x % 9 < 3 { 40 } else { 200 };
            image::Luma([paper + grain.get_pixel(x, y).0[0] / 16])
        });
        let found = noise_variance(&picture);
        assert!((15.0..60.0).contains(&found), "{found}");
        assert_eq!(noise_variance(&grain), MOST_NOISE * MOST_NOISE);
        assert_eq!(
            noise_variance(&GrayImage::from_pixel(9, 9, image::Luma([7]))),
            0.0
        );
        assert_eq!(noise_variance(&GrayImage::new(2, 2)), 0.0);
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
            differ: [(0, 0), (1, 1), (1, 2), (0, 4), (5, 5), (6, 4)].into(),
        };
        assert_eq!(survey.largest_difference(), 3);
        assert!((survey.depth() - 104.0).abs() < 4.0, "{}", survey.depth());
        assert!((survey.share() - 1100.0 / 1106.0).abs() < 1e-9);
    }
}
