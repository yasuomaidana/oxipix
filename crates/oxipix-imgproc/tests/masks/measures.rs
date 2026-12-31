//! Known answers for the mask operations built on the distance transform and the morphology: thin regions, the band
//! along an edge and the erosion with a border rule. Called through the public interface, compared exactly.

use crate::draw::{draw, rectangles};
use image::{GrayImage, Luma};
use oxipix_imgproc::morph::{Border, edge_band, erode, erode_with_border};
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

/// The square in the corner touches the frame, the other one does not: only the first depends on the rule.
#[rstest]
#[case::ignored(Border::Ignored, (1, 1), &[
    "###.......",
    "###.......",
    "###.......",
    "..........",
    "......##..",
    "......##..",
    "..........",
    "..........",
])]
#[case::empty(Border::Empty, (1, 1), &[
    "..........",
    ".##.......",
    ".##.......",
    "..........",
    "......##..",
    "......##..",
    "..........",
    "..........",
])]
#[case::empty_along_rows(Border::Empty, (1, 0), &[
    ".##.......",
    ".##.......",
    ".##.......",
    ".##...##..",
    "......##..",
    "......##..",
    "......##..",
    "..........",
])]
#[case::empty_down_columns(Border::Empty, (0, 1), &[
    "..........",
    "####......",
    "####......",
    "..........",
    ".....####.",
    ".....####.",
    "..........",
    "..........",
])]
fn erosion_of_a_mask_that_touches_the_frame(
    #[case] border: Border,
    #[case] radii: (u32, u32),
    #[case] expected: &[&str],
) {
    let mask = rectangles((10, 8), &[(0, 0, 4, 4), (5, 3, 4, 4)]);
    let eroded = erode_with_border(&mask, radii.0, radii.1, border);
    assert_eq!(eroded, draw(expected));
}

#[rstest]
fn erosion_by_nothing_gives_the_mask_back(
    #[values(Border::Ignored, Border::Empty)] border: Border,
) {
    let mask = rectangles((10, 8), &[(0, 0, 4, 4), (5, 3, 4, 4)]);
    assert_eq!(erode_with_border(&mask, 0, 0, border), mask);
}

#[test]
fn the_default_border_is_the_rule_of_erode() {
    let mask = rectangles((10, 8), &[(0, 0, 4, 4), (5, 3, 4, 4)]);
    let eroded = erode_with_border(&mask, 1, 1, Border::default());
    assert_eq!(eroded, erode(&mask, 1, 1));
}

/// The FNV-1a hashes of what OpenCV 5.1.0 gives for the same picture: `cv2.erode` with a rectangle of ones,
/// `BORDER_CONSTANT` and `borderValue=0`. Every platform must reproduce them. The radii take the short and the long
/// window paths, on a picture that is split among threads when the crate is built with `parallel`.
#[rstest]
#[case::small((1, 1), 15_466_373_058_747_684_889)]
#[case::fold((7, 3), 16_172_306_720_519_672_473)]
#[case::long((16, 40), 10_351_730_490_304_059_697)]
fn erosion_with_an_empty_outside_equals_opencv(#[case] radii: (u32, u32), #[case] expected: u64) {
    let picture = GrayImage::from_fn(1024, 768, |x, y| {
        let mixed = (y * 1024 + x).wrapping_mul(2_654_435_761);
        // Mostly bright with a few dark pixels, so that windows differ.
        Luma([if mixed >> 20 == 0 {
            0
        } else {
            100 + (mixed >> 25) as u8
        }])
    });
    let eroded = erode_with_border(&picture, radii.0, radii.1, Border::Empty);
    let hash = eroded
        .iter()
        .fold(0xCBF2_9CE4_8422_2325_u64, |hash, value| {
            (hash ^ u64::from(*value)).wrapping_mul(0x0100_0000_01B3)
        });
    assert_eq!(hash, expected);
}
