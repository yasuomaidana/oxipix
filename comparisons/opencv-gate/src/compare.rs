//! How far an output of oxipix is from the raw output of OpenCV.

use crate::placement::{self, Canvas};
use std::collections::HashMap;

/// An output. OpenCV writes the same numbers in the same order as raw little-endian values.
pub enum Data {
    /// 8-bit samples.
    Bytes(Vec<u8>),
    /// 8-bit RGBA pixels.
    Rgba(Vec<u8>),
    /// RGBA pixels of a warp, and which of them show the edge of the source, see [`crate::edge`].
    Warp(Vec<u8>, Vec<bool>),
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

    /// The measured numbers for `gate.py`, which compares each. A panorama has its size and mean.
    pub fn numbers(&self) -> Vec<f64> {
        match self {
            Self::Values(v) => v.clone(),
            Self::Panorama { ours, .. } => ours.numbers().to_vec(),
            _ => Vec::new(),
        }
    }

    /// The bytes OpenCV would have written for this output.
    pub fn raw(&self) -> Vec<u8> {
        let bytes = |v: &[f64]| v.iter().flat_map(|x| x.to_le_bytes()).collect();
        match self {
            Self::Bytes(v) | Self::Rgba(v) | Self::Warp(v, _) => v.clone(),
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
/// the larger of the shares missing and too many, of OpenCV's number. A different number of samples is an `error`.
///
/// Warps add `edge`, the share of pixels that differ in opacity on the edge of the source, and `inner`, the largest
/// difference of all other pixels. Rows add `top`, the `off` of the first [`TOP`] rows of each side alone. A
/// panorama reports both sides against the known picture instead, see [`placement::report`], and frames without
/// overlap report `stitched` and `cv_stitched`, 1 for a side that did not refuse them.
pub fn report(ours: &Data, theirs: &[u8]) -> String {
    match ours {
        Data::Bytes(v) | Data::Rgba(v) => samples(widen(v), widen(theirs)),
        Data::Warp(v, band) if v.len() == theirs.len() => {
            let (edge, inner) = by_place(v, theirs, band);
            let all = samples(widen(v), widen(theirs));
            format!("{{\"edge\": {edge}, \"inner\": {inner}, {}", &all[1..])
        }
        Data::Warp(v, _) => samples(widen(v), widen(theirs)),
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

/// The share of pixels in the band that differ in opacity, and the largest difference of all others.
fn by_place(ours: &[u8], theirs: &[u8], band: &[bool]) -> (f64, u8) {
    let (mut edge, mut inner) = (0usize, 0u8);
    let pixels = ours
        .as_chunks::<4>()
        .0
        .iter()
        .zip(theirs.as_chunks::<4>().0);
    for ((a, b), on_edge) in pixels.zip(band) {
        if *on_edge && a[3] != b[3] {
            edge += 1;
        } else {
            inner = a
                .iter()
                .zip(b)
                .fold(inner, |m, (x, y)| m.max(x.abs_diff(*y)));
        }
    }
    (edge as f64 / band.len().max(1) as f64, inner)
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

/// Rows without an equal one on the other side: the larger of what is missing and what is too many, as a share of
/// OpenCV's rows.
fn alone(ours: &[Vec<f64>], theirs: &[Vec<f64>]) -> f64 {
    let key =
        |row: &[f64]| -> Vec<i64> { row.iter().map(|v| (v * 1000.0).round() as i64).collect() };
    let mut open: HashMap<Vec<i64>, i64> = HashMap::new();
    ours.iter()
        .for_each(|r| *open.entry(key(r)).or_default() += 1);
    theirs
        .iter()
        .for_each(|r| *open.entry(key(r)).or_default() -= 1);
    let extra: i64 = open.values().filter(|v| **v > 0).sum();
    let missing: i64 = -open.values().filter(|v| **v < 0).sum::<i64>();
    extra.max(missing) as f64 / theirs.len().max(1) as f64
}
