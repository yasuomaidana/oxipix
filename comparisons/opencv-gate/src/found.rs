//! Things found in a mask: rows of numbers, connected components and contours.

use std::collections::HashMap;

/// Connected components.
pub struct Components {
    /// One number per pixel, 0 for the background.
    pub labels: Vec<u32>,
    /// Box, area and centre of the component with number `i + 1`.
    pub stats: Vec<[f64; 7]>,
}

/// One contour.
#[derive(Clone)]
pub struct Outline {
    /// Area and box.
    pub measures: [f64; 5],
    /// The pixels in the order they were followed.
    pub points: Vec<(i32, i32)>,
}

impl Components {
    pub fn rows(&self) -> Vec<Vec<f64>> {
        self.stats.iter().map(|s| s[..5].to_vec()).collect()
    }
}

/// Area, box and number of points of every contour.
pub fn measured(found: &[Outline]) -> Vec<Vec<f64>> {
    let row = |c: &Outline| [&c.measures[..], &[c.points.len() as f64]].concat();
    found.iter().map(row).collect()
}

/// Rows that are compared alone in `top`: a deskew reads the 100 strongest lines.
const TOP: usize = 100;

/// The differences of rows of numbers in any order as JSON, see [`crate::compare::report`].
pub fn report_rows(ours: &[Vec<f64>], theirs: &[f64]) -> String {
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
