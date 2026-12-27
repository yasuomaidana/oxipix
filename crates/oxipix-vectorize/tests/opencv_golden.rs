//! Outlines and polygons against OpenCV 5.1.0. `data/gen_contours_golden.py` wrote the answers and describes the file.

use image::{Rgba, RgbaImage};
use oxipix_vectorize::{
    VectorizeConfig, approx_closed_polygon, trace_moore_neighbor_contours, vectorize_rgba_to_svg,
};
use rstest::rstest;

type Points = Vec<(i32, i32)>;

/// A contour of OpenCV and its polygon at each tolerance.
struct Outline {
    points: Points,
    polygons: Vec<(f64, Points)>,
}

/// A picture, one string per row with `#` for ink, or a bare chain of points when there are no rows.
struct Record {
    name: &'static str,
    rows: Vec<&'static str>,
    outlines: Vec<Outline>,
}

fn data() -> impl Iterator<Item = (&'static str, &'static str)> {
    let lines = include_str!("data/contours.txt").lines();
    lines.map(|line| line.split_once(' ').unwrap_or((line, "")))
}

fn points(text: &str) -> Points {
    let number = |v: &str| v.parse().expect("an integer");
    text.split_whitespace()
        .map(|p| p.split_once(',').expect("x,y"))
        .map(|(x, y)| (number(x), number(y)))
        .collect()
}

/// All records of `kind`.
fn records(kind: &str) -> Vec<Record> {
    let mut all: Vec<(&str, Record)> = Vec::new();
    for (key, rest) in data() {
        if matches!(key, "mask" | "chain" | "noise") {
            let (rows, outlines) = (Vec::new(), Vec::new());
            let name = rest;
            all.push((
                key,
                Record {
                    name,
                    rows,
                    outlines,
                },
            ));
        }
        let Some((_, record)) = all.last_mut() else {
            continue;
        };
        match key {
            "row" => record.rows.push(rest),
            "contour" => record.outlines.push(Outline {
                points: points(rest),
                polygons: Vec::new(),
            }),
            "poly" => {
                let (tolerance, polygon) = rest.split_once(' ').expect("a tolerance");
                let tolerance = tolerance.parse().expect("a number");
                let outline = record.outlines.last_mut().expect("a contour first");
                outline.polygons.push((tolerance, points(polygon)));
            }
            _ => {}
        }
    }
    all.retain(|(k, _)| *k == kind);
    assert!(!all.is_empty(), "no {kind} records");
    all.into_iter().map(|(_, record)| record).collect()
}

impl Record {
    fn size(&self) -> (usize, usize) {
        (self.rows[0].len(), self.rows.len())
    }

    fn grid(&self) -> Vec<bool> {
        let cells = self.rows.iter().flat_map(|row| row.bytes());
        cells.map(|c| c == b'#').collect()
    }
}

/// `chain` with its coordinates multiplied, as the public functions return them.
fn scaled(chain: &[(i32, i32)], (sx, sy): (f32, f32)) -> Vec<(f32, f32)> {
    let scale = |&(x, y): &(i32, i32)| (x as f32 * sx, y as f32 * sy);
    chain.iter().map(scale).collect()
}

/// Every contour, hole or not, with OpenCV's first point, direction and points. Only the order of the list is the
/// other way round.
#[rstest]
#[case(1.0, 1.0)]
#[case(4.0, 2.5)]
fn traced_contours_are_those_of_find_contours(#[case] sx: f32, #[case] sy: f32) {
    for record in records("mask") {
        let (width, height) = record.size();
        let traced = trace_moore_neighbor_contours(&record.grid(), width, height, sx, sy);
        let theirs = record.outlines.iter().rev();
        let theirs: Vec<_> = theirs.map(|o| scaled(&o.points, (sx, sy))).collect();
        assert_eq!(traced, theirs, "{}", record.name);
    }
}

#[rstest]
#[case("mask")]
#[case("chain")]
fn simplified_contours_are_those_of_approx_poly_dp(#[case] kind: &str) {
    for record in records(kind) {
        for outline in &record.outlines {
            for (tolerance, theirs) in &outline.polygons {
                let ours = approx_closed_polygon(&outline.points, *tolerance);
                assert_eq!(&ours, theirs, "{} at {tolerance}", record.name);
            }
        }
    }
}

/// The whole pipeline, on a page that shows every cell of the mask as `step` by `step` pixels, but only one pixel of the
/// last column and row: the polygons of at least three points, at a tolerance of so many pixels.
#[rstest]
fn paths_of_a_page_are_the_polygons_of_opencv(#[values(1, 4)] step: u32) {
    for record in records("mask") {
        let (width, height) = record.size();
        let grid = record.grid();
        // One level of grey has no Otsu level that separates anything.
        if grid.iter().all(|&ink| ink == grid[0]) {
            continue;
        }
        let side = |cells: usize| (cells as u32 - 1) * step + 1;
        let page = RgbaImage::from_fn(side(width), side(height), |x, y| {
            let ink = grid[(y / step) as usize * width + (x / step) as usize];
            Rgba(if ink { [0, 0, 0, 255] } else { [255; 4] })
        });
        for at in 0..record.outlines[0].polygons.len() {
            let config = VectorizeConfig {
                grid_step: step as f32,
                rdp_epsilon: record.outlines[0].polygons[at].0 as f32 * step as f32,
            };
            let graphic = vectorize_rgba_to_svg(&page, config);
            assert!(graphic.paths.iter().all(|path| path.is_closed));
            let ours: Vec<_> = graphic.paths.into_iter().map(|path| path.points).collect();
            let polygons = record.outlines.iter().rev().map(|o| &o.polygons[at].1);
            let theirs: Vec<_> = polygons
                .filter(|polygon| polygon.len() >= 3)
                .map(|polygon| scaled(polygon, (step as f32, step as f32)))
                .collect();
            assert_eq!(ours, theirs, "{} with {config:?}", record.name);
        }
    }
}

/// The generator of `noise` in the script.
fn noise(cells: usize, level: u32) -> Vec<bool> {
    let mut state = 0x9e37_79b9_u32;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 24 < level
    };
    (0..cells).map(|_| next()).collect()
}

fn digest(chains: impl Iterator<Item = Points>) -> u64 {
    let words = chains.flat_map(|chain| {
        let numbers = chain.iter().flat_map(|&(x, y)| [x as u64, y as u64]);
        let mut words = vec![chain.len() as u64];
        words.extend(numbers);
        words
    });
    words.fold(0xcbf2_9ce4_8422_2325, |hash, word| {
        (hash ^ word).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn large_noise_has_the_digest_of_opencv() {
    let tolerances = [0.0, 0.375, 1.0, 1.5, 3.0];
    for record in records("noise") {
        let fields: Vec<&str> = record.name.split(' ').collect();
        let [width, height, level, count] =
            [0, 1, 2, 3].map(|i| fields[i].parse::<usize>().expect("a number"));
        let grid = noise(width * height, level as u32);
        let traced = trace_moore_neighbor_contours(&grid, width, height, 1.0, 1.0);
        assert_eq!(traced.len(), count, "{}", record.name);
        let chains = traced.iter().rev().flat_map(|contour| {
            let contour: Points = contour.iter().map(|&(x, y)| (x as i32, y as i32)).collect();
            let polygons = tolerances.map(|t| approx_closed_polygon(&contour, t));
            std::iter::once(contour).chain(polygons)
        });
        assert_eq!(
            format!("{:016x}", digest(chains)),
            fields[4],
            "{}",
            record.name
        );
    }
}
