//! Where two strips could overlap: every place on reduced strips, and the best ones followed to full size.

use super::planes::{Relief, Strips, dot};
use oxipix_core::rows::for_each_shared_band;
use std::ops::RangeInclusive;

/// The part of the common width by which a strip may be shifted across the axis.
const MAX_DRIFT: f64 = 0.05;
/// Products that the search on reduced strips takes at most; the strips are halved until it does.
const BUDGET: f64 = 6e7;
/// Places followed from the smallest strips. There, rows of text are a few pixels high. A true overlap that is half a pixel
/// off scores less than many that are off by whole rows; at the next size it is clearly better.
const FIRST: usize = 48;
/// Places followed from each larger size.
const FOLLOWED: usize = 12;
/// The part of the best score at one size that a place needs to be followed to the next one.
const HOPEFUL: f64 = 0.5;
/// Score from which a place is measured. A place that can win or be a rival has more.
const PROMISING: f64 = 0.5;
/// Pixels compared at most when a place is followed. Larger overlaps are read in steps.
const SAMPLE: usize = 1 << 18;
/// Mean square of the differences that blank paper may have by chance, for each pixel.
const FLOOR: f64 = 1.0;

/// Lines up to which the surroundings of an overlap, which only one of the strips shows, can move the best place by a
/// pixel.
const SMALL: u32 = 100;

/// How the second strip lies on the first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Place {
    pub(super) overlap: u32,
    pub(super) drift: i64,
}

impl Place {
    /// The first columns of the first and of the second strip that lie on each other.
    pub(super) fn columns(self) -> (usize, usize) {
        let drift = self.drift.unsigned_abs() as usize;
        if self.drift > 0 {
            (drift, 0)
        } else {
            (0, drift)
        }
    }
}

/// Two strips at one size, and how far they may be shifted there.
struct Level {
    a: Relief,
    b: Relief,
    /// The energies of the lines of each strip.
    energies: (Vec<i64>, Vec<i64>),
    reach: Reach,
}

impl Level {
    fn new(strips: &Strips, overlaps: &RangeInclusive<u32>, drift: i64, factor: u32) -> Self {
        let reduced;
        let strips = if factor == 1 {
            strips
        } else {
            reduced = strips.reduced(factor);
            &reduced
        };
        let (a, b) = strips.reliefs(factor);
        let most = (overlaps.end() / factor).min(a.height() as u32).max(1);
        let least = (overlaps.start() / factor).clamp(1, most);
        let energies = |relief: &Relief| relief.rows().map(|row| dot(row, row)).collect();
        Self {
            energies: (energies(&a), energies(&b)),
            a,
            b,
            reach: Reach {
                overlaps: least..=most,
                drift: drift / i64::from(factor),
            },
        }
    }

    /// The correlation of the overlaps at `place`, over every `step`th line.
    fn score(&self, place: Place, step: usize) -> f64 {
        let (left_a, left_b) = place.columns();
        let len = self.a.width - left_a.max(left_b);
        let start = self.a.height() - place.overlap as usize;
        let (mut shared, mut energy) = (0, (0, 0));
        for y in (0..place.overlap as usize).step_by(step) {
            let (a, b) = (self.a.row(start + y), self.b.row(y));
            shared += dot(&a[left_a..][..len], &b[left_b..][..len]);
            energy.0 += self.energies.0[start + y];
            energy.1 += self.energies.1[y];
        }
        let lines = (place.overlap as usize).div_ceil(step);
        correlation(shared, energy, lines * self.a.width)
    }

    /// The score of every drift for every overlap, one row for each overlap.
    fn scores(&self) -> Vec<f64> {
        let sums = |energies: &[i64]| -> Vec<i64> {
            let sum = energies.iter().scan(0, |sum, energy| {
                *sum += energy;
                Some(*sum)
            });
            std::iter::once(0).chain(sum).collect()
        };
        let (sums_a, sums_b) = (sums(&self.energies.0), sums(&self.energies.1));
        let drifts = 2 * self.reach.drift as usize + 1;
        let (least, count) = (
            *self.reach.overlaps.start() as usize,
            self.reach.overlaps.clone().count(),
        );
        let mut scores = vec![0.0; drifts * count];
        for_each_shared_band(2, &mut scores, drifts, |first, band| {
            for (k, row) in band.chunks_exact_mut(drifts).enumerate() {
                let overlap = least + first + k;
                let start = self.a.height() - overlap;
                let mut shared = vec![0i64; drifts];
                for y in 0..overlap {
                    let (a, b) = (self.a.row(start + y), self.b.row(y));
                    for (sum, drift) in shared.iter_mut().zip(-self.reach.drift..) {
                        let (left_a, left_b) = Place { overlap: 0, drift }.columns();
                        *sum += dot(&a[left_a..], &b[left_b..]);
                    }
                }
                let energy = (sums_a[self.a.height()] - sums_a[start], sums_b[overlap]);
                for (score, shared) in row.iter_mut().zip(shared) {
                    *score = correlation(shared, energy, overlap * self.a.width);
                }
            }
        });
        scores
    }

    /// The places with the best scores, none next to another.
    fn peaks(&self) -> Vec<Place> {
        let scores = self.scores();
        let drifts = 2 * self.reach.drift as usize + 1;
        let place = |at: usize| Place {
            overlap: self.reach.overlaps.start() + (at / drifts) as u32,
            drift: (at % drifts) as i64 - self.reach.drift,
        };
        let mut order: Vec<usize> = (0..scores.len()).collect();
        order.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]));
        let mut peaks: Vec<Place> = Vec::new();
        for place in order.into_iter().map(place) {
            if peaks.iter().all(|peak| !is_next(*peak, place, 1)) {
                peaks.push(place);
            }
            if peaks.len() == FIRST {
                break;
            }
        }
        peaks
    }

    /// Finds the places of the level before, which was half as large, again. The hopeless ones are left out.
    fn follow(&self, places: &[Place]) -> Vec<Place> {
        let (least, most) = (*self.reach.overlaps.start(), *self.reach.overlaps.end());
        let mut found: Vec<(Place, f64)> = places.iter().map(|place| (*place, 0.0)).collect();
        for_each_shared_band(2, &mut found, 1, |_, band| {
            for (place, score) in band {
                let near = Place {
                    overlap: (2 * place.overlap).clamp(least, most),
                    drift: 2 * place.drift,
                };
                let step = (near.overlap as usize * self.a.width).div_ceil(SAMPLE);
                (*place, *score) = self.reach.uphill(near, |place| self.score(place, step));
            }
        });
        found.sort_by(|a, b| b.1.total_cmp(&a.1));
        let best = found.first().map_or(0.0, |(_, score)| *score);
        let mut followed: Vec<Place> = Vec::new();
        for (place, score) in found {
            if score >= HOPEFUL * best && !followed.contains(&place) {
                followed.push(place);
            }
        }
        followed.truncate(FOLLOWED);
        followed
    }
}

/// The places that may be tried.
struct Reach {
    overlaps: RangeInclusive<u32>,
    drift: i64,
}

impl Reach {
    /// The place with the best score near `place`, reached in a few steps of one pixel, and the score.
    fn uphill(&self, mut place: Place, score: impl Fn(Place) -> f64) -> (Place, f64) {
        let mut best = score(place);
        for _ in 0..4 {
            let from = place;
            for next in self.around(from) {
                let score = score(next);
                if score > best {
                    (best, place) = (score, next);
                }
            }
            if place == from {
                break;
            }
        }
        (place, best)
    }

    fn around(&self, place: Place) -> impl Iterator<Item = Place> {
        let steps = (-1..=1).flat_map(|lines| (-1..=1).map(move |drift| (lines, drift)));
        let next = steps.map(move |(lines, drift)| Place {
            overlap: place.overlap.saturating_add_signed(lines),
            drift: place.drift + drift,
        });
        next.filter(move |next| *next != place && self.contains(next))
    }

    fn contains(&self, place: &Place) -> bool {
        self.overlaps.contains(&place.overlap) && place.drift.abs() <= self.drift
    }
}

/// Whether two places are within `reach` of each other in both directions.
fn is_next(one: Place, other: Place, reach: u32) -> bool {
    one.overlap.abs_diff(other.overlap) <= reach
        && one.drift.abs_diff(other.drift) <= u64::from(reach)
}

fn correlation(shared: i64, (a, b): (i64, i64), pixels: usize) -> f64 {
    let floor = FLOOR * pixels as f64;
    shared as f64 / ((a as f64 + floor) * (b as f64 + floor)).sqrt()
}

/// The power of two by which the strips are reduced for the search over all places.
fn first_factor(strips: &Strips, drift: i64) -> u32 {
    let (w, h) = (f64::from(strips.a.width()), f64::from(strips.a.height()));
    let cost = |factor: u32| {
        let f = f64::from(factor);
        w * h * h / 2.0 / f.powi(3) * (2.0 * drift as f64 / f + 1.0)
    };
    let mut factor = 1;
    while cost(factor) > BUDGET {
        factor *= 2;
    }
    factor
}

/// The places at which the strips are most alike, at full size. `None` when one strip has no print.
pub(super) fn best_places(strips: &Strips, overlaps: &RangeInclusive<u32>) -> Option<Vec<Place>> {
    let drift = (f64::from(strips.a.width()) * MAX_DRIFT) as i64;
    let full = Level::new(strips, overlaps, drift, 1);
    if !(full.a.has_print() && full.b.has_print()) {
        return None;
    }
    let mut factor = first_factor(strips, drift);
    let mut level = &full;
    let mut reduced;
    if factor > 1 {
        reduced = Level::new(strips, overlaps, drift, factor);
        level = &reduced;
    }
    let mut places = level.peaks();
    while factor > 1 {
        factor /= 2;
        level = &full;
        if factor > 1 {
            reduced = Level::new(strips, overlaps, drift, factor);
            level = &reduced;
        }
        places = level.follow(&places);
    }
    places.retain(|place| full.score(*place, 1) >= PROMISING);
    for place in places.iter_mut().filter(|place| place.overlap <= SMALL) {
        let likeness = |place| strips.measure(place).likeness;
        *place = full.reach.uphill(*place, likeness).0;
    }
    Some(places)
}
