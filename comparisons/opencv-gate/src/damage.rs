//! Outputs made wrong on purpose, to check that the limits notice.

use crate::compare::Data;
use crate::found::{Components, Found, Outline};
use crate::placement::Canvas;

/// Text lines on a page: a picture off by one of them is wrong.
const LINES: usize = 64;

impl Data {
    /// Makes the output wrong. `height` is that of a plain picture. Kinds:
    /// - any picture: `shift` (one text line too low), `row` (last row inverted), `seam` (middle row black), `block`
    ///   (46x46 black pixels), `hole` (0.4 % of the pixels in the middle transparent), `alpha` (one pixel in 100 half
    ///   transparent), `one` (one sample by one level), `next` (the one after it), `more` (one
    ///   sample in 8 by one level), `two` (the same by two levels);
    /// - panorama also: `blank` (all white), `taller` (three white rows too many), and its `shift` moves the lower
    ///   half only;
    /// - numbers: `one` (the first by 2), `more` (all 10 % too large);
    /// - rows: `one` and `more` (one, or one in 8, moved), `rotate` (every line one degree on);
    /// - components: `one` (a box one pixel off), `pixel` (one pixel with a wrong label), `swap` (the numbers of the
    ///   first two components exchanged), and `same`, the right answer with every label renumbered;
    /// - contours: `one` (an area off by 1), `point` (one point moved by a pixel), `lost` and `extra` as above, and
    ///   `same`, the right answer in another order, from other start points and the other way round;
    /// - a refusal: `one` (a stitch after all), `mute` (frames that do overlap are refused too).
    pub fn damage(&mut self, kind: &str, height: usize) {
        match self {
            Self::Bytes(v) => damage_picture(v, kind, height, 1),
            Self::Rgba(v) | Self::Warp(v, _) => damage_picture(v, kind, height, 4),
            Self::Values(v) => damage_numbers(v, kind),
            Self::Found(Found::Rows(v)) => damage_rows(v, kind),
            Self::Found(Found::Components(c)) => damage_components(c, kind),
            Self::Found(Found::Contours(v)) => damage_contours(v, kind),
            Self::Panorama { ours, .. } => damage_canvas(ours, kind),
            Self::Stitched { apart, overlapping } => damage_refusal(apart, overlapping, kind),
            Self::Floats(_) => panic!("no damage {kind} for floats"),
        }
    }
}

fn damage_refusal(apart: &mut bool, overlapping: &mut bool, kind: &str) {
    match kind {
        "one" => *apart = true,
        "mute" => *overlapping = false,
        other => panic!("no damage {other} for a refusal"),
    }
}

fn damage_canvas(ours: &mut Canvas, kind: &str) {
    let row = ours.width * 4;
    match kind {
        "blank" => ours.pixels.fill(255),
        "taller" => {
            ours.height += 3;
            ours.pixels.resize(ours.height * row, 255);
        }
        "shift" => {
            let (half, lines) = (ours.height / 2, ours.height / LINES);
            ours.pixels[half * row..].rotate_right(lines * row);
        }
        other => damage_picture(&mut ours.pixels, other, ours.height, 4),
    }
}

/// Fills `side.0` x `side.1` pixels in the middle of the picture with black of opacity `alpha`.
fn paint(v: &mut [u8], row: usize, channels: usize, side: (usize, usize), alpha: u8) {
    let (width, height) = (row / channels, v.len() / row);
    let (left, top) = ((width - side.0) / 2, (height - side.1) / 2);
    for line in v.chunks_exact_mut(row).skip(top).take(side.1) {
        for pixel in line[left * channels..][..side.0 * channels].chunks_exact_mut(channels) {
            pixel.fill(0);
            if let Some(a) = pixel.get_mut(3) {
                *a = alpha;
            }
        }
    }
}

fn damage_picture(v: &mut [u8], kind: &str, height: usize, channels: usize) {
    let row = v.len() / height;
    let hole = ((v.len() / channels) as f64 * 0.004).sqrt() as usize;
    match kind {
        "shift" => v.rotate_right(row * (height / LINES)),
        "row" => {
            let last = v.len() - row;
            let colours = v[last..].iter_mut().enumerate().filter(|(i, _)| i % 4 != 3);
            colours.for_each(|(_, b)| *b = 255 - *b);
        }
        "seam" => paint(v, row, channels, (row / channels, 1), 255),
        "block" => paint(v, row, channels, (46, 46), 255),
        "hole" => paint(v, row, channels, (hole, hole), 0),
        "alpha" => v.iter_mut().skip(3).step_by(400).for_each(|a| *a = 128),
        other => damage_samples(v, other),
    }
}

fn damage_samples(v: &mut [u8], kind: &str) {
    match kind {
        "one" => v[0] ^= 1,
        "next" => v[1] ^= 1,
        "more" => v.iter_mut().step_by(8).for_each(|b| *b ^= 1),
        "two" => v.iter_mut().step_by(8).for_each(|b| *b ^= 2),
        other => panic!("no damage {other} for pictures"),
    }
}

fn damage_numbers(v: &mut [f64], kind: &str) {
    match kind {
        "one" => v[0] += 2.0,
        "more" => v.iter_mut().for_each(|x| *x *= 1.1),
        other => panic!("no damage {other} for numbers"),
    }
}

fn damage_rows(v: &mut [Vec<f64>], kind: &str) {
    match kind {
        "one" => v[0][0] += 1.0,
        "more" => v.iter_mut().step_by(8).for_each(|r| r[0] += 0.25),
        "rotate" => v.iter_mut().for_each(|r| r[1] += 1.0),
        other => panic!("no damage {other} for rows"),
    }
}

fn damage_components(c: &mut Components, kind: &str) {
    match kind {
        "one" => c.stats[0][0] += 1.0,
        "pixel" => {
            let last = c.labels.iter().rposition(|&l| l > 0);
            c.labels[last.expect("a component")] = 0;
        }
        "swap" => c.stats.swap(0, 1),
        "same" => {
            let most = c.stats.len() as u32;
            c.stats.reverse();
            let inked = c.labels.iter_mut().filter(|l| **l > 0);
            inked.for_each(|l| *l = most + 1 - *l);
        }
        other => panic!("no damage {other} for components"),
    }
}

fn damage_contours(v: &mut Vec<Outline>, kind: &str) {
    match kind {
        "one" => v[0].measures[0] += 1.0,
        "point" => v[0].points[0].0 += 1,
        "lost" => v.truncate(v.len() * 94 / 100),
        "extra" => v.extend_from_within(..v.len().div_ceil(100) * 6),
        "same" => {
            v.reverse();
            v.iter_mut().for_each(|c| {
                c.points.reverse();
                let third = c.points.len() / 3;
                c.points.rotate_left(third);
            });
        }
        other => panic!("no damage {other} for contours"),
    }
}
