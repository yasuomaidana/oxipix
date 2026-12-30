//! Known answers for the two mask operations built on the distance transform and the morphology: thin regions and
//! the band along an edge. Called through the public interface, compared exactly.

use crate::draw::{draw, rectangles};
use oxipix_imgproc::morph::edge_band;
use oxipix_imgproc::thin::{ThinOptions, thin_regions};
use rstest::rstest;

#[test]
fn a_thin_bar_is_one_region_with_its_area_and_box() {
    let bar = (10, 8, 40, 3);
    let mask = rectangles((60, 20), &[bar]);
    let report = thin_regions(&mask, 9.0, &ThinOptions::default());
    assert_eq!(report.background, []);
    let [region] = report.foreground[..] else {
        panic!("one region expected: {report:?}");
    };
    assert_eq!((region.width, region.area, region.bbox), (3.0, 120, bar));
    assert_eq!(region.location.1, 9, "the middle row of the bar");
}

#[test]
fn only_the_bridge_between_two_squares_is_thin() {
    let mask = rectangles(
        (62, 30),
        &[(5, 5, 20, 20), (25, 13, 12, 3), (37, 5, 20, 20)],
    );
    let report = thin_regions(&mask, 6.0, &ThinOptions::default());
    assert_eq!(report.background, []);
    let [region] = report.foreground[..] else {
        panic!("one region expected: {report:?}");
    };
    assert_eq!((region.width, region.location.1), (3.0, 14));
    assert!((25..37).contains(&region.location.0), "{region:?}");
}

#[test]
fn a_narrow_gap_between_two_squares_is_thin_background() {
    let mask = rectangles((53, 30), &[(5, 5, 20, 20), (28, 5, 20, 20)]);
    let report = thin_regions(&mask, 6.0, &ThinOptions::default());
    assert_eq!(report.foreground, []);
    let [region] = report.background[..] else {
        panic!("one region expected: {report:?}");
    };
    assert_eq!((region.width, region.location.0), (3.0, 26));
}

#[rstest]
#[case::both_sides(1, 1, &[
    ".#######.",
    ".#######.",
    ".##...##.",
    ".##...##.",
    ".##...##.",
    ".#######.",
    ".#######.",
])]
#[case::outside(1, 0, &[
    ".#######.",
    ".#.....#.",
    ".#.....#.",
    ".#.....#.",
    ".#.....#.",
    ".#.....#.",
    ".#######.",
])]
#[case::inside(0, 2, &[
    ".........",
    "..#####..",
    "..#####..",
    "..##.##..",
    "..#####..",
    "..#####..",
    ".........",
])]
fn edge_band_of_a_square(#[case] outer: u32, #[case] inner: u32, #[case] expected: &[&str]) {
    let mask = rectangles((9, 7), &[(2, 1, 5, 5)]);
    assert_eq!(edge_band(&mask, outer, inner), draw(expected));
}

/// Everything outside the picture counts as not set, so the band also runs along the frame.
#[test]
fn edge_band_runs_along_the_frame() {
    let mask = rectangles((7, 6), &[(0, 0, 4, 4)]);
    let expected = [
        "#####..", "#..##..", "#..##..", "#####..", "#####..", ".......",
    ];
    assert_eq!(edge_band(&mask, 1, 1), draw(&expected));
}
