//! How far an output of oxipix is from the raw output of OpenCV.

use std::collections::{HashMap, HashSet};

/// An output. OpenCV writes the same numbers in the same order as raw little-endian values.
pub enum Data {
    /// 8-bit samples.
    Bytes(Vec<u8>),
    /// 8-bit RGBA pixels.
    Rgba(Vec<u8>),
    Floats(Vec<f32>),
    /// Measured numbers.
    Values(Vec<f64>),
    /// Things found, a row of numbers each; their order does not matter.
    Rows(Vec<Vec<f64>>),
}

/// The differences as JSON: number of samples `n`, share that differs `off`, largest `max`, mean `mean` and
/// 99.9th percentile `p999` of the absolute differences, and the largest relative one `rel`. For rows, `off` is
/// the share of rows without an equal row on the other side. A different number of samples is an `error`.
///
/// RGBA pictures add `edge`, the share of pixels whose opacity differs (a warp that fades or cuts the edge of its
/// source), and `inner`, the `p999` of the other pixels. Rows of two numbers add `near`, the share without a row on
/// the other side that is at most 1 away in both.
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
    let mut seen = 0;
    let inner = levels.iter().position(|n| {
        seen += n;
        seen * 1000 >= same * 999
    });
    let edge = 1.0 - (same / 4) as f64 / pairs().count().max(1) as f64;
    (edge, inner.unwrap_or(0))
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

/// Rows of one side without a partner on the other, as a share of the rows of both.
fn unmatched(ours: &[Vec<f64>], theirs: &[f64]) -> String {
    let width = ours.first().map_or(1, Vec::len);
    let theirs: Vec<Vec<f64>> = theirs.chunks(width).map(Vec::from).collect();
    let mut open: HashMap<Vec<i64>, i64> = HashMap::new();
    for (row, step) in ours
        .iter()
        .map(|r| (r, 1))
        .chain(theirs.iter().map(|r| (r, -1)))
    {
        *open.entry(key(row, 1000.0)).or_default() += step;
    }
    let (n, m) = (ours.len(), theirs.len());
    let share = |alone: usize| alone as f64 / (n + m).max(1) as f64;
    let off = share(open.values().map(|v| v.unsigned_abs() as usize).sum());
    let near = if width == 2 {
        format!(
            ", \"near\": {}",
            share(far(ours, &theirs) + far(&theirs, ours))
        )
    } else {
        String::new()
    };
    format!("{{\"n\": {n}, \"opencv_n\": {m}, \"off\": {off}{near}}}")
}

fn key(row: &[f64], scale: f64) -> Vec<i64> {
    row.iter().map(|v| (v * scale).round() as i64).collect()
}

/// How many `rows` have no row of `others` within 1 of them in both numbers (which are whole on both sides).
fn far(rows: &[Vec<f64>], others: &[Vec<f64>]) -> usize {
    let known: HashSet<Vec<i64>> = others.iter().map(|r| key(r, 1.0)).collect();
    let close = |row: &Vec<f64>| {
        let at = key(row, 1.0);
        (0..9).any(|k| known.contains(&vec![at[0] + k / 3 - 1, at[1] + k % 3 - 1]))
    };
    rows.iter().filter(|row| !close(row)).count()
}
