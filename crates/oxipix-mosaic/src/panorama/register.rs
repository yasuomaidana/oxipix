//! The map between two overlapping frames, or the reason why there is none to be trusted.
//!
//! Pages of text repeat: letters, words and whole rows. So keypoint matches only propose maps. A map is accepted
//! only when the survey sees no print that contradicts it in the part that the frames would share, when that part is large
//! enough, and when no other offset does nearly as well.

use super::blocks::Comparison;
use super::features::{Frame, matches};
use super::homography::{
    IDENTITY, Mat3, Match, apply, corners, distance, inliers, looseness, multiply, plausible,
    similarity, tighten,
};
use super::survey::Survey;
use oxipix_imgproc::features::hamming;
use std::cmp::Reverse;
use std::collections::BTreeMap;

/// RANSAC rounds for each proposal.
const ROUNDS: usize = 2000;
/// Proposals tried before giving up.
const PROPOSALS: usize = 5;
/// Fewest matches, and fewest blocks, that support a map.
const LEAST: usize = 8;
/// How far a match may be from a proposal, as a part of the longer side: a proposal has no perspective.
const LOOSE: f64 = 0.0125;
/// Search ranges of the blocks, in pixels, one refinement after the other.
const REACHES: [usize; 3] = [6, 4, 3];
/// Part of the compared blocks below which refining a map is given up,
const HOPELESS: f64 = 0.2;
/// and part of the printed squares that must look alike in the end.
const ACCEPTED: f64 = 0.9;
/// Squares that differ side by side, at most. Rounding at the edge of the print makes one or two; one character that
/// is not the same makes five or more when it is large, but often fewer when a whole page is in the photo.
const BLEMISH: usize = 3;
/// How far the squares that look alike must reach in every direction, as a part of the shorter side. A few equal
/// rows prove nothing, and one line of print does not tell how the frame is tilted.
const DEPTH: f64 = 0.15;
/// Pixels that a corner of the later frame may move for an error of one pixel in every square.
const LOOSE_END: f64 = 8.0;
/// Loss of correlation at which another map fits as well.
const AS_WELL: f32 = 0.001;
/// Part of the printed squares that may look alike at another offset, relative to the accepted map.
const RIVAL: f64 = 0.6;
/// Side in pixels of the squares in which offsets are counted, and how many of the fullest are examined.
const BIN: f64 = 12.0;
const RIVALS: usize = 6;
/// Hamming distance up to which two corners look the same when offsets are counted.
const SAME_LOOK: u32 = 48;
/// Corners of the later frame, at most, whose look-alikes are counted. It bounds the memory of the pairs.
const SAMPLE: usize = 1000;

/// Why two frames were not registered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Refusal {
    /// No map makes the frames agree.
    NoOverlap,
    /// More than one does.
    Ambiguous,
}

/// Deterministic pseudo-random numbers (an LCG), so stitching is repeatable.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as usize) % below
    }
}

/// The similarity that most matches support within `tolerance`.
fn propose(matches: &[Match], tolerance: f64) -> Option<Mat3> {
    let mut random = Lcg(0xc0ffee);
    let mut best = (LEAST - 1, None);
    for _ in 0..ROUNDS {
        let mut pick = || matches[random.next(matches.len())];
        let pair = [pick(), pick()];
        let plausible = |m: &Mat3| (0.5..2.0).contains(&m[0].hypot(m[3]));
        let Some(model) = similarity(&pair).filter(plausible) else {
            continue;
        };
        let supporters = inliers(&model, matches, tolerance).len();
        if supporters > best.0 {
            best = (supporters, Some(model));
        }
    }
    best.1
}

/// Moves `map` to where the blocks look most alike.
fn refine(earlier: &Frame, later: &Frame, mut map: Mat3) -> Option<Mat3> {
    for reach in REACHES {
        let found = Comparison::new(earlier, later, &map)?.run(reach);
        if found.share() < HOPELESS {
            return None;
        }
        map = tighten(map, &found.alike, &[f64::MAX, 6.0, 3.0, 1.5], LEAST)?;
    }
    Some(map)
}

/// Whether the frames agree under `map` in all of the shared part, and in enough of it.
fn proven(earlier: &Frame, later: &Frame, map: &Mat3, survey: &Survey) -> bool {
    let (w, h) = earlier.picture.dimensions();
    plausible(map, later.picture.dimensions())
        && survey.alike.len() >= LEAST
        && survey.share() >= ACCEPTED
        && survey.largest_difference() <= BLEMISH
        && survey.depth() >= DEPTH * f64::from(w.min(h))
}

/// The first proposal whose frames agree. The matches behind a failed one are dropped before the next.
fn search(earlier: &Frame, later: &Frame) -> Option<(Mat3, Survey)> {
    let mut open = matches(earlier, later);
    let (w, h) = earlier.picture.dimensions();
    let loose = (LOOSE * f64::from(w.max(h))).max(3.0);
    for _ in 0..PROPOSALS {
        if open.len() < LEAST {
            break;
        }
        let proposal = propose(&open, loose)?;
        let refined = tighten(proposal, &open, &[loose, loose, loose / 2.0], LEAST)
            .and_then(|map| refine(earlier, later, map));
        if let Some(map) = refined
            && let Some(compared) = Comparison::new(earlier, later, &map).map(Comparison::fine)
            && let survey = compared.survey(compared.faintest())
            && proven(earlier, later, &map, &survey)
        {
            return Some((map, survey));
        }
        open.retain(|m| distance(apply(&proposal, m.0), m.1) >= loose);
    }
    None
}

/// Pairs of corners, later and earlier, that look the same but that `map` does not bring together. Four bytes a pair,
/// and at most `SAMPLE` times the corners of the earlier frame.
fn look_alikes(earlier: &Frame, later: &Frame, map: &Mat3) -> Vec<(u16, u16)> {
    let mut pairs = Vec::new();
    let step = later.points.len().div_ceil(SAMPLE).max(1);
    for from in (0..later.points.len()).step_by(step) {
        let (at, own) = (apply(map, later.points[from]), &later.descriptors[from]);
        let others = earlier.points.iter().zip(&earlier.descriptors).enumerate();
        pairs.extend(
            others
                .filter(|(_, (to, other))| {
                    hamming(own, other) <= SAME_LOOK && distance(at, **to) > BIN
                })
                .map(|(to, _)| (from as u16, to as u16)),
        );
    }
    pairs
}

/// The other places at which most look-alikes would bring the frames together: for each one those pairs.
fn rivals(earlier: &Frame, later: &Frame, map: &Mat3) -> Vec<Vec<Match>> {
    let pairs = look_alikes(earlier, later, map);
    let places: Vec<_> = later.points.iter().map(|p| apply(map, *p)).collect();
    let offset = |(from, to): &(u16, u16)| {
        let (at, to) = (places[usize::from(*from)], earlier.points[usize::from(*to)]);
        (to.0 - at.0, to.1 - at.1)
    };
    let bin = |v: f64| (v / BIN).round() as i32;
    let mut votes: BTreeMap<(i32, i32), u32> = BTreeMap::new();
    for (x, y) in pairs.iter().map(offset) {
        *votes.entry((bin(x), bin(y))).or_default() += 1;
    }
    let mut ranked: Vec<_> = votes.into_iter().collect();
    ranked.sort_by_key(|(_, count)| Reverse(*count));
    let mut chosen: Vec<(f64, f64)> = Vec::new();
    for ((x, y), _) in ranked {
        let place = (f64::from(x) * BIN, f64::from(y) * BIN);
        if chosen.iter().all(|c| distance(*c, place) > 2.5 * BIN) {
            chosen.push(place);
        }
        if chosen.len() == RIVALS {
            break;
        }
    }
    let matched = |(from, to): &(u16, u16)| {
        (
            later.points[usize::from(*from)],
            earlier.points[usize::from(*to)],
        )
    };
    chosen
        .iter()
        .map(|place| {
            let near = pairs
                .iter()
                .filter(|pair| distance(offset(pair), *place) < 2.0 * BIN);
            near.map(matched).collect()
        })
        .collect()
}

/// The part of the printed squares that look alike under the map that `pairs` suggest. Print has steps of `ink`.
fn rival_share(earlier: &Frame, later: &Frame, pairs: &[Match], ink: f32) -> f64 {
    tighten(IDENTITY, pairs, &[f64::MAX, BIN, BIN / 2.0], LEAST)
        .and_then(|map| refine(earlier, later, map))
        .and_then(|map| Comparison::new(earlier, later, &map))
        .map(|compared| compared.fine().survey(ink))
        .filter(|survey| survey.alike.len() >= LEAST)
        .map_or(0.0, |survey| survey.share())
}

/// The shift by whole pixels next to `map`, a map between frames at full size, when it fits the squares that look
/// alike as well as `map` does. Frames cut from one picture are then copied exactly.
fn whole_shift(earlier: &Frame, later: &Frame, map: &Mat3, alike: &[(f64, f64)]) -> Option<Mat3> {
    let ends =
        corners(later.picture.dimensions()).map(|(x, y)| (x * later.shrink, y * later.shrink));
    let middle = (ends[2].0 / 2.0, ends[2].1 / 2.0);
    let to = apply(map, middle);
    let mut shift = IDENTITY;
    (shift[2], shift[5]) = ((to.0 - middle.0).round(), (to.1 - middle.1).round());
    let near = ends
        .iter()
        .all(|end| distance(apply(map, *end), apply(&shift, *end)) < 1.0);
    let likeness = |full: &Mat3| {
        let reduced = rescale(full, 1.0 / earlier.shrink, 1.0 / later.shrink);
        Some(
            Comparison::new(earlier, later, &reduced)?
                .fine()
                .likeness(alike),
        )
    };
    (near && likeness(&shift)? >= likeness(map)? - AS_WELL).then_some(shift)
}

/// `map` between frames whose pixels are `earlier` and `later` times as many a side.
fn rescale(map: &Mat3, earlier: f64, later: f64) -> Mat3 {
    let scale = |s: f64| [s, 0.0, 0.0, 0.0, s, 0.0, 0.0, 0.0, 1.0];
    multiply(&scale(earlier), &multiply(map, &scale(1.0 / later)))
}

/// The homography from the pixels of `later` to those of `earlier`.
pub(super) fn register(earlier: &Frame, later: &Frame) -> Result<Mat3, Refusal> {
    let (map, survey) = search(earlier, later).ok_or(Refusal::NoOverlap)?;
    let ink = survey.telling();
    let rivalled = rivals(earlier, later, &map)
        .iter()
        .any(|others| rival_share(earlier, later, others, ink) >= RIVAL * survey.share());
    if rivalled {
        return Err(Refusal::Ambiguous);
    }
    let full = rescale(&map, earlier.shrink, later.shrink);
    if let Some(shift) = whole_shift(earlier, later, &full, &survey.alike) {
        return Ok(shift);
    }
    let corners = corners(later.picture.dimensions()).map(|c| apply(&map, c));
    let held = looseness(&survey.alike, &corners).is_some_and(|loose| loose <= LOOSE_END);
    held.then_some(full).ok_or(Refusal::NoOverlap)
}

/// The maps from every frame to the first one, or the first pair of frames that has none.
pub(super) fn register_all(frames: &[Frame]) -> Result<Vec<Mat3>, (usize, Refusal)> {
    let mut to_first = vec![IDENTITY];
    for (k, pair) in frames.windows(2).enumerate() {
        let step = register(&pair[0], &pair[1]).map_err(|refusal| (k, refusal))?;
        to_first.push(multiply(&to_first[k], &step));
    }
    Ok(to_first)
}
