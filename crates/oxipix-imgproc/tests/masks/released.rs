//! Known answers for the exact Euclidean distance transform and for binary erosion, dilation, opening and closing.
//!
//! Every expected value follows from the definition of the operation and is compared exactly, so a platform that
//! differs in one bit fails. The file uses only what the release 0.2.1 has: to check a release, copy it with `draw.rs`
//! into `tests/masks` of an empty crate that depends on that version of `oxipix-imgproc`, and on `image` and `rstest`,
//! next to a `main.rs` that declares the two modules.

use crate::draw::{draw, rectangles};
use image::{GrayImage, Luma};
use oxipix_imgproc::distance::euclidean;
use oxipix_imgproc::morph::{close, dilate, erode, open};
use rstest::rstest;

/// Asserts that every distance is the correctly rounded square root of the expected squared distance.
fn assert_distances(mask: &GrayImage, squared: impl Fn(u32, u32) -> u32) {
    let found = euclidean(mask);
    assert_eq!(found.len(), mask.len());
    for ((x, y, _), found) in mask.enumerate_pixels().zip(found) {
        let expected = (squared(x, y) as f32).sqrt();
        assert_eq!(found.to_bits(), expected.to_bits(), "pixel ({x}, {y})");
    }
}

#[test]
fn distance_is_measured_to_the_nearer_of_two_zero_pixels() {
    let mask = draw(&["#######", "#.#####", "#######", "#####.#", "#######"]);
    let squared = [
        [2, 1, 2, 5, 10, 9, 10],
        [1, 0, 1, 4, 5, 4, 5],
        [2, 1, 2, 5, 2, 1, 2],
        [5, 4, 5, 4, 1, 0, 1],
        [10, 9, 10, 5, 2, 1, 2],
    ];
    assert_distances(&mask, |x, y| squared[y as usize][x as usize]);
}

/// The frame is not an edge of the mask: only zero pixels count. Any value but 0 is set. The larger picture is
/// split among threads when the crate is built with `parallel`.
#[rstest]
#[case::corner((5, 4), (0, 0), 1)]
#[case::one_row((9, 1), (6, 0), 255)]
#[case::one_column((1, 9), (0, 2), 128)]
#[case::large((1024, 768), (300, 500), 255)]
fn distance_to_a_single_zero_pixel(
    #[case] size: (u32, u32),
    #[case] zero: (u32, u32),
    #[case] value: u8,
) {
    let mut mask = GrayImage::from_pixel(size.0, size.1, Luma([value]));
    mask.put_pixel(zero.0, zero.1, Luma([0]));
    assert_distances(&mask, |x, y| {
        x.abs_diff(zero.0).pow(2) + y.abs_diff(zero.1).pow(2)
    });
}

#[test]
fn distance_is_zero_where_nothing_is_set() {
    assert_distances(&GrayImage::new(6, 3), |_, _| 0);
}

type Morph = fn(&GrayImage, u32, u32) -> GrayImage;

/// Pixels outside the picture do not take part, so erosion does not eat into a shape from the frame.
#[rstest]
#[case::erode(erode, (1, 1), &[
    "####......",
    "####......",
    "####......",
    "####.####.",
    ".....####.",
    ".....####.",
], &[
    "###.......",
    "###.......",
    "###.......",
    "..........",
    "......##..",
    "......##..",
])]
#[case::dilate(dilate, (1, 1), &[
    "#.........",
    "..........",
    "....#.....",
    "..........",
    ".........#",
], &[
    "##........",
    "##.###....",
    "...###....",
    "...###..##",
    "........##",
])]
#[case::dilate_along_rows(dilate, (2, 0), &[
    "#.........",
    "..........",
    "....#.....",
    "..........",
    ".........#",
], &[
    "###.......",
    "..........",
    "..#####...",
    "..........",
    ".......###",
])]
#[case::open_drops_a_speck_and_a_spur(open, (1, 1), &[
    "###..#....",
    "####......",
    "###..####.",
    ".....####.",
    ".....####.",
], &[
    "###.......",
    "###.......",
    "###..####.",
    ".....####.",
    ".....####.",
])]
#[case::close_fills_a_hole_and_a_gap(close, (1, 1), &[
    "...........",
    "...........",
    "..###.###..",
    "..#.#.###..",
    "..###.###..",
    "...........",
    "...........",
    "..........#",
], &[
    "...........",
    "...........",
    "..#######..",
    "..#######..",
    "..#######..",
    "...........",
    "...........",
    "..........#",
])]
fn morphology_of_a_drawn_mask(
    #[case] operation: Morph,
    #[case] radii: (u32, u32),
    #[case] mask: &[&str],
    #[case] expected: &[&str],
) {
    assert_eq!(operation(&draw(mask), radii.0, radii.1), draw(expected));
}

/// A rectangle shrinks and grows by the radius, and opening and closing give it back. The radii take the short and
/// the long window paths, on a picture that is split among threads when the crate is built with `parallel`.
#[rstest]
fn morphology_of_a_large_rectangle(#[values(1, 7, 8, 15, 16, 40)] r: u32) {
    let size = (1024, 768);
    let (x, y, w, h) = (200, 150, 500, 400);
    let mask = rectangles(size, &[(x, y, w, h)]);
    let smaller = rectangles(size, &[(x + r, y + r, w - 2 * r, h - 2 * r)]);
    let larger = rectangles(size, &[(x - r, y - r, w + 2 * r, h + 2 * r)]);
    assert!(erode(&mask, r, r) == smaller, "erosion");
    assert!(dilate(&mask, r, r) == larger, "dilation");
    assert!(open(&mask, r, r) == mask, "opening");
    assert!(close(&mask, r, r) == mask, "closing");
}
