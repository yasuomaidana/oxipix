//! How far an output of oxipix is from the raw output of OpenCV.

use crate::placement::{self, Canvas};
use std::collections::HashMap;

/// An output. OpenCV writes the same numbers in the same order as raw little-endian values.
pub enum Data {
    /// 8-bit samples.
    Bytes(Vec<u8>),
    /// 8-bit RGBA pixels.
    Rgba(Vec<u8>),
    Floats(Vec<f32>),
    /// Measured numbers.
    Values(Vec<f64>),
    /// Things found, a row of numbers each. Their order matters only for `top`, which takes the first ones.
    Rows(Vec<Vec<f64>>),
    /// A stitched picture and what it should show. OpenCV writes its width and height before the pixels.
    Panorama {
        ours: Canvas,
        truth: Canvas,
    },
    /// Whether frames that do not overlap were stitched all the same, which is wrong. OpenCV writes 0 or 1.
    Stitched(bool),
}

impl Data {
    /// What a hopeless opponent of a panorama writes: no limit may depend on how good OpenCV is. Any other output is
    /// compared with itself.
    pub fn opponent(&self) -> Vec<u8> {
        match self {
            Self::Panorama { truth, .. } => truth.blank().raw(),
            other => other.raw(),
        }
    }

    /// The bytes OpenCV would have written for this output.
    pub fn raw(&self) -> Vec<u8> {
        let bytes = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
        match self {
            Self::Bytes(v) | Self::Rgba(v) => v.clone(),
            Self::Floats(v) => v.iter().flat_map(|x| x.to_le_bytes()).collect(),
            Self::Values(v) => bytes(v),
            Self::Rows(v) => bytes(&v.concat()),
            Self::Panorama { ours, .. } => ours.raw(),
            Self::Stitched(done) => bytes(&[f64::from(*done)]),
        }
    }
}

/// The differences as JSON: number of samples `n`, share that differs `off`, largest `max`, mean `mean` and
/// 99.9th percentile `p999` of the absolute differences, and the largest relative one `rel`. For rows, `off` is
/// the share of rows without an equal row on the other side. A different number of samples is an `error`.
///
/// RGBA pictures add `edge`, the share of pixels whose opacity differs (a warp that fades or cuts the edge of its
/// source), and `inner`, the `p999` of the other pixels. Rows add `top`, the `off` of the first [`TOP`] rows of each
/// side alone. A panorama reports both sides against the known picture instead, see [`placement::report`], and frames without overlap
/// report `stitched` and `cv_stitched`, 1 for a side that did not refuse them.
pub fn report(ours: &Data, theirs: &[u8]) -> String {
    match ours {
        Data::Bytes(v) => samples(widen(v), widen(theirs)),
        Data::Rgba(v) if v.len() == theirs.len() => {
            let (edge, inner) = by_opacity(v, theirs);
            let all = samples(widen(v), widen(theirs));
            format!("{{\"edge\": {edge}, \"inner\": {inner}, {}", &all[1..])
        }
        Data::Rgba(v) => samples(widen(v), widen(theirs)),
        Data::Floats(v) => samples(
            v.iter().map(|&x| f64::from(x)).collect(),
            numbers(theirs, |b| f64::from(f32::from_le_bytes(b))),
        ),
        Data::Values(v) => samples(v.clone(), numbers(theirs, f64::from_le_bytes)),
        Data::Rows(v) => unmatched(v, &numbers(theirs, f64::from_le_bytes)),
        Data::Panorama { ours, truth } => placement::report(ours, &Canvas::from_raw(theirs), truth),
        Data::Stitched(done) => {
            let theirs = numbers(theirs, f64::from_le_bytes)[0];
            format!(
                "{{\"stitched\": {}, \"cv_stitched\": {theirs}}}",
                u8::from(*done)
            )
        }
    }
}

fn widen(raw: &[u8]) -> Vec<f64> {
    raw.iter().map(|&b| f64::from(b)).collect()
}

fn numbers<const N: usize>(raw: &[u8], read: fn([u8; N]) -> f64) -> Vec<f64> {
    raw.as_chunks::<N>().0.iter().map(|&b| read(b)).collect()
}

/// The share of pixels with different alpha, and the 99.9th percentile of the differences of all others.
fn by_opacity(ours: &[u8], theirs: &[u8]) -> (f64, usize) {
    let pairs = || {
        ours.as_chunks::<4>()
            .0
            .iter()
            .zip(theirs.as_chunks::<4>().0)
    };
    let mut levels = [0usize; 256];
    for (a, b) in pairs().filter(|(a, b)| a[3] == b[3]) {
        a.iter()
            .zip(b)
            .for_each(|(x, y)| levels[usize::from(x.abs_diff(*y))] += 1);
    }
    let same: usize = levels.iter().sum();
    let edge = 1.0 - (same / 4) as f64 / pairs().count().max(1) as f64;
    (edge, placement::percentile(&levels))
}

fn samples(ours: Vec<f64>, theirs: Vec<f64>) -> String {
    let n = ours.len();
    if n != theirs.len() || n == 0 {
        return format!("{{\"error\": \"{n} samples, OpenCV {}\"}}", theirs.len());
    }
    let relative = |(a, b): (&f64, &f64)| (a - b).abs() / b.abs().max(1.0);
    let rel = ours.iter().zip(&theirs).map(relative).fold(0.0, f64::max);
    let mut apart: Vec<f64> = ours
        .iter()
        .zip(&theirs)
        .map(|(a, b)| (a - b).abs())
        .collect();
    let off = apart.iter().filter(|d| **d > 0.0).count() as f64 / n as f64;
    let mean = apart.iter().sum::<f64>() / n as f64;
    let max = apart.iter().copied().fold(0.0, f64::max);
    let p999 = *apart
        .select_nth_unstable_by((n - 1) * 999 / 1000, f64::total_cmp)
        .1;
    format!(
        "{{\"n\": {n}, \"off\": {off}, \"max\": {max}, \"mean\": {mean}, \"p999\": {p999}, \"rel\": {rel}}}"
    )
}

/// Rows that are compared alone in `top`: a deskew reads the 100 strongest lines.
const TOP: usize = 100;

fn unmatched(ours: &[Vec<f64>], theirs: &[f64]) -> String {
    let width = ours.first().map_or(1, Vec::len);
    let theirs: Vec<Vec<f64>> = theirs.chunks(width).map(Vec::from).collect();
    let (n, m) = (ours.len(), theirs.len());
    let off = alone(ours, &theirs);
    let top = alone(&ours[..n.min(TOP)], &theirs[..m.min(TOP)]);
    format!("{{\"n\": {n}, \"opencv_n\": {m}, \"off\": {off}, \"top\": {top}}}")
}

/// Rows of one side without a partner on the other, as a share of the rows of both.
fn alone(ours: &[Vec<f64>], theirs: &[Vec<f64>]) -> f64 {
    let key =
        |row: &[f64]| -> Vec<i64> { row.iter().map(|v| (v * 1000.0).round() as i64).collect() };
    let mut open: HashMap<Vec<i64>, i64> = HashMap::new();
    let signed = ours
        .iter()
        .map(|r| (r, 1))
        .chain(theirs.iter().map(|r| (r, -1)));
    for (row, step) in signed {
        *open.entry(key(row)).or_default() += step;
    }
    let unpaired: u64 = open.values().map(|v| v.unsigned_abs()).sum();
    unpaired as f64 / (ours.len() + theirs.len()).max(1) as f64
}
