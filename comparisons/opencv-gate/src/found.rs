//! Things found in a mask: rows of numbers, connected components and contours.

use std::collections::HashMap;

/// Connected components.
pub struct Components {
    /// One number per pixel, 0 for the background.
    pub labels: Vec<u32>,
    /// Box, area and centre of the component with number `i + 1`, the centre as precise as an `f32`.
    pub stats: Vec<[f64; 7]>,
}

/// One contour.
#[derive(Clone)]
pub struct Outline {
    /// Area and box.
    pub measures: [f64; 5],
    /// The pixels in the order they were followed.
    pub points: Vec<Point>,
}

type Point = (i32, i32);

/// Things found in a mask.
pub enum Found {
    /// A row of numbers each. Their order matters only for `top`, which takes the first ones.
    Rows(Vec<Vec<f64>>),
    Components(Components),
    Contours(Vec<Outline>),
}

impl Found {
    pub fn len(&self) -> usize {
        match self {
            Self::Rows(v) => v.len(),
            Self::Components(c) => c.stats.len(),
            Self::Contours(v) => v.len(),
        }
    }

    /// The bytes OpenCV would have written for this output.
    pub fn raw(&self) -> Vec<u8> {
        match self {
            Self::Rows(v) => bytes(&v.concat()).collect(),
            Self::Components(c) => c.raw(),
            Self::Contours(v) => raw_contours(v),
        }
    }

    /// The differences as JSON, see [`crate::compare::report`].
    pub fn report(&self, theirs: &[u8]) -> String {
        match self {
            Self::Rows(v) => report_rows(v, theirs),
            Self::Components(c) => c.report(theirs),
            Self::Contours(v) => report_contours(v, theirs),
        }
    }
}

fn bytes(numbers: &[f64]) -> impl Iterator<Item = u8> {
    numbers.iter().flat_map(|v| v.to_le_bytes())
}

fn numbers(raw: &[u8]) -> Vec<f64> {
    let eights = raw.as_chunks::<8>().0;
    eights.iter().map(|&b| f64::from_le_bytes(b)).collect()
}

impl Components {
    /// The number of components, seven numbers each, and the labels as 32-bit integers.
    fn raw(&self) -> Vec<u8> {
        let mut raw: Vec<u8> = bytes(&[self.stats.len() as f64]).collect();
        raw.extend(bytes(self.stats.as_flattened()));
        raw.extend(self.labels.iter().flat_map(|l| l.to_le_bytes()));
        raw
    }

    fn from_raw(raw: &[u8]) -> Self {
        let (count, rest) = raw.split_at(8);
        let (stats, labels) = rest.split_at(numbers(count)[0] as usize * 7 * 8);
        let labels = labels.as_chunks::<4>().0;
        Self {
            labels: labels.iter().map(|&b| u32::from_le_bytes(b)).collect(),
            stats: numbers(stats).as_chunks::<7>().0.to_vec(),
        }
    }

    /// The number each component has in `other`, read at its first pixel. The background is 0 on both sides.
    fn partners(&self, other: &Self) -> Vec<Option<u32>> {
        let most = self.labels.iter().max().map_or(0, |&l| l as usize);
        let mut there = vec![None; most.max(self.stats.len()) + 1];
        there[0] = Some(0);
        for (&here, &label) in self.labels.iter().zip(&other.labels) {
            there[here as usize].get_or_insert(label);
        }
        there
    }

    /// Components whose numbers are not those of their partner in `other`.
    fn unlike(&self, other: &Self, there: &[Option<u32>]) -> usize {
        let partner = |i: usize| other.stats.get((there[i + 1]? as usize).checked_sub(1)?);
        let rows = self.stats.iter().enumerate();
        rows.filter(|(i, s)| partner(*i) != Some(s)).count()
    }

    /// The differences from OpenCV's components as JSON, whatever number each side gives to a component:
    /// `pixels` with another label, `off`, the share of components with another box, area or centre, and
    /// `renumbered`, how many components have another number.
    fn report(&self, theirs: &[u8]) -> String {
        let theirs = Self::from_raw(theirs);
        let (n, m) = (self.labels.len(), theirs.labels.len());
        if n != m {
            return format!("{{\"error\": \"{n} labels, OpenCV {m}\"}}");
        }
        let (there, back) = (self.partners(&theirs), theirs.partners(self));
        let same =
            |(a, b): (&u32, &u32)| there[*a as usize] == Some(*b) && back[*b as usize] == Some(*a);
        let pairs = self.labels.iter().zip(&theirs.labels);
        let pixels = pairs.filter(|pair| !same(*pair)).count();
        let unlike = self.unlike(&theirs, &there).max(theirs.unlike(self, &back));
        let off = unlike as f64 / theirs.stats.len().max(1) as f64;
        let moved = |(i, l): &(usize, &Option<u32>)| **l != Some(*i as u32);
        let renumbered = there.iter().enumerate().filter(moved).count();
        format!(
            "{{\"n\": {}, \"opencv_n\": {}, \"off\": {off}, \"pixels\": {pixels}, \"renumbered\": {renumbered}}}",
            self.stats.len(),
            theirs.stats.len()
        )
    }
}

impl Outline {
    /// The measures and then the points.
    fn row(&self) -> Vec<f64> {
        let points = self.points.iter().flat_map(|p| [p.0, p.1]).map(f64::from);
        self.measures.into_iter().chain(points).collect()
    }

    /// The same closed line from its smallest point on, in the direction that gives the smaller list.
    fn normal(&self) -> Self {
        let first = self.points.iter().min();
        let back: Vec<Point> = self.points.iter().rev().copied().collect();
        let from = |way: &[Point], i: usize| [&way[i..], &way[..i]].concat();
        let lists = [&self.points, &back].into_iter().flat_map(|way| {
            let starts = (0..way.len()).filter(|&i| Some(&way[i]) == first);
            starts.map(|i| from(way, i)).collect::<Vec<_>>()
        });
        Self {
            measures: self.measures,
            points: lists.min().unwrap_or_default(),
        }
    }
}

/// The number of points, the measures and the points of every contour.
fn raw_contours(found: &[Outline]) -> Vec<u8> {
    let one = |c: &Outline| [vec![c.points.len() as f64], c.row()].concat();
    found
        .iter()
        .flat_map(|c| bytes(&one(c)).collect::<Vec<_>>())
        .collect()
}

fn contours(raw: &[u8]) -> Vec<Outline> {
    let all = numbers(raw);
    let (mut rest, mut found) = (&all[..], Vec::new());
    while let Some((&count, tail)) = rest.split_first() {
        let (row, next) = tail.split_at(5 + 2 * count as usize);
        let points = row[5..].as_chunks::<2>().0;
        found.push(Outline {
            measures: std::array::from_fn(|i| row[i]),
            points: points.iter().map(|&[x, y]| (x as i32, y as i32)).collect(),
        });
        rest = next;
    }
    found
}

/// The differences of contours in any order as JSON. A contour is equal to another one if its area, its box and all
/// its points are, whatever point it starts at and whichever way round it goes; `off` is as for rows. `turned` is the
/// `off` without that freedom.
fn report_contours(ours: &[Outline], theirs: &[u8]) -> String {
    let theirs = contours(theirs);
    let as_found = |c: &[Outline]| -> Vec<_> { c.iter().map(Outline::row).collect() };
    let normal = |c: &[Outline]| -> Vec<_> { c.iter().map(|o| o.normal().row()).collect() };
    let off = alone(&normal(ours), &normal(&theirs));
    let turned = alone(&as_found(ours), &as_found(&theirs));
    let (n, m) = (ours.len(), theirs.len());
    format!("{{\"n\": {n}, \"opencv_n\": {m}, \"off\": {off}, \"turned\": {turned}}}")
}

/// Rows that are compared alone in `top`: a deskew reads the 100 strongest lines.
const TOP: usize = 100;

/// The differences of rows of numbers in any order as JSON, see [`crate::compare::report`].
fn report_rows(ours: &[Vec<f64>], theirs: &[u8]) -> String {
    let width = ours.first().map_or(1, Vec::len);
    let theirs: Vec<Vec<f64>> = numbers(theirs).chunks(width).map(Vec::from).collect();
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
