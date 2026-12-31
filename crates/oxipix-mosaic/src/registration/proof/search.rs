//! Where two strips could overlap: every place on reduced strips, and the best ones followed to full size.

use super::planes::{Relief, Strips, dot};
use oxipix_core::rows::for_each_shared_band;
use std::ops::RangeInclusive;

/// The part of the common width by which a strip may be shifted across the axis.
const MAX_DRIFT: f64 = 0.05;
/// Products that the search on reduced strips takes at most; the strips are halved until it does.
const BUDGET: f64 = 6e7;
/// Places followed from the reduced strips.
const FOLLOWED: usize = 12;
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
        Self {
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
        let (mut ab, mut aa, mut bb) = (0, 0, 0);
        for y in (0..place.overlap as usize).step_by(step) {
            let a = &self.a.row(start + y)[left_a..][..len];
            let b = &self.b.row(y)[left_b..][..len];
            ab += dot(a, b);
            aa += dot(a, a);
            bb += dot(b, b);
        }
        correlation(ab, (aa, bb), len * (place.overlap as usize).div_ceil(step))
    }

    /// The score of every drift for every overlap, one row for each overlap.
    fn scores(&self) -> Vec<f64> {
        let sums = |relief: &Relief| -> Vec<i64> {
            let sum = relief.rows().scan(0, |sum, row| {
                *sum += dot(row, row);
                Some(*sum)
            });
            std::iter::once(0).chain(sum).collect()
        };
        let (sums_a, sums_b) = (sums(&self.a), sums(&self.b));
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
            if peaks.len() == FOLLOWED {
                break;
            }
        }
        peaks
    }

    /// Moves a place uphill, by at most a few pixels.
    fn climb(&self, place: Place) -> Place {
        let step = (place.overlap as usize * self.a.width).div_ceil(SAMPLE);
        self.reach.uphill(place, |place| self.score(place, step))
    }
}

/// The places that may be tried.
#[derive(Clone)]
pub(super) struct Reach {
    overlaps: RangeInclusive<u32>,
    drift: i64,
}

impl Reach {
    /// The place with the best score near `place`, reached in a few steps of one pixel.
    pub(super) fn uphill(&self, mut place: Place, score: impl Fn(Place) -> f64) -> Place {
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
        place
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
        let mut followed: Vec<Place> = Vec::new();
        for place in places {
            let near = Place {
                overlap: (2 * place.overlap)
                    .clamp(*level.reach.overlaps.start(), *level.reach.overlaps.end()),
                drift: 2 * place.drift,
            };
            let place = level.climb(near);
            if !followed.contains(&place) {
                followed.push(place);
            }
        }
        places = followed;
    }
    places.retain(|place| full.score(*place, 1) >= PROMISING);
    for place in places.iter_mut().filter(|place| place.overlap <= SMALL) {
        *place = full
            .reach
            .uphill(*place, |place| strips.measure(place).likeness);
    }
    Some(places)
}
