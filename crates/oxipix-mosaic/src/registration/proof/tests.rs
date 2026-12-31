use super::*;
use crate::panorama::scenes::{INVOICE_WIDTH, hash, invoice, printed};
use OverlapAxis::{Horizontal, Vertical};
use OverlapRefusal::{Ambiguous, Blank, NoOverlap, TooSmall};
use image::{Rgba, imageops::crop_imm};
use rstest::rstest;

/// Pixels for each dot of the type.
const DOT: u32 = 2;
/// Rows of an invoice are this many pixels apart.
const ROW: u32 = 11 * DOT;

fn gray(v: u8) -> Rgba<u8> {
    Rgba([v, v, v, 255])
}

/// The rows as they are printed, with nothing around them.
fn page(rows: &[String]) -> RgbaImage {
    let height = rows.len() as u32 * ROW;
    RgbaImage::from_fn(INVOICE_WIDTH as u32 * DOT, height, |x, y| {
        let dot = |v: u32| f64::from(v / DOT) + 0.5;
        gray(if printed(rows, dot(x), dot(y)) {
            40
        } else {
            245
        })
    })
}

/// Two parts of the page that share `overlap` lines, the second one `drift` further across the axis. The cut to the right
/// goes through the names of the goods, since the middle of the page is blank.
fn cut(page: &RgbaImage, axis: OverlapAxis, overlap: u32, drift: u32) -> (RgbaImage, RgbaImage) {
    let (w, h) = page.dimensions();
    let part = |x, y, w, h| crop_imm(page, x, y, w, h).to_image();
    match axis {
        Vertical => {
            let (w, len) = (w - drift, (h + overlap) / 2);
            (
                part(0, 0, w, len),
                part(drift, len - overlap, w, h + overlap - len),
            )
        }
        Horizontal => {
            let (h, len) = (h - drift, w / 5 + overlap);
            (
                part(0, 0, len, h),
                part(len - overlap, drift, w + overlap - len, h),
            )
        }
    }
}

/// The picture in other light, with noise of up to 8 grey levels.
fn taken_again(img: &RgbaImage, light: f64, seed: u32) -> RgbaImage {
    RgbaImage::from_fn(img.width(), img.height(), |x, y| {
        let noise = f64::from(hash(x + seed * 7919, y) % 17) - 8.0;
        gray((f64::from(img.get_pixel(x, y)[0]) * light + noise) as u8)
    })
}

/// The picture with as much blank paper left and right, and above and below.
fn with_margins(img: &RgbaImage, across: u32, along: u32) -> RgbaImage {
    let (w, h) = img.dimensions();
    let mut out = RgbaImage::from_pixel(w + 2 * across, h + 2 * along, gray(245));
    image::imageops::replace(&mut out, img, i64::from(across), i64::from(along));
    out
}

fn find(
    (a, b): &(RgbaImage, RgbaImage),
    axis: OverlapAxis,
) -> Result<StripOverlap, OverlapRefusal> {
    find_strip_overlap(a, b, axis, 0.05, 0.6)
}

fn strength_along(pair: &(RgbaImage, RgbaImage), axis: OverlapAxis) -> f64 {
    find(pair, axis).map_or(0.0, |found| found.strength())
}

/// The other axis is refused or has less to show.
fn assert_axis(pair: &(RgbaImage, RgbaImage), axis: OverlapAxis) {
    let (down, right) = (
        strength_along(pair, Vertical),
        strength_along(pair, Horizontal),
    );
    assert_eq!(down > right, axis == Vertical, "{down} down, {right} right");
}

#[rstest]
#[case::two_rows(Vertical, 2 * ROW, 0)]
#[case::a_tenth(Vertical, 50, 0)]
#[case::a_third(Vertical, 170, 0)]
#[case::the_most(Vertical, 300, 0)]
#[case::shifted(Vertical, 90, 7)]
#[case::to_the_right_a_tenth(Horizontal, 40, 0)]
#[case::to_the_right_shifted(Horizontal, 130, 9)]
fn parts_of_a_page_are_joined_where_they_were_cut(
    #[case] axis: OverlapAxis,
    #[case] overlap: u32,
    #[case] drift: u32,
    #[values(1, 2)] seed: u32,
    #[values((0, 0), (60, 0), (20, 90))] margins: (u32, u32),
) {
    let page = with_margins(&page(&invoice(32, seed)), margins.0, margins.1);
    let pair = cut(&page, axis, overlap, drift);
    let found = find(&pair, axis).expect("an overlap");
    assert_eq!((found.overlap, found.drift), (overlap, i64::from(drift)));
    assert!(
        found.likeness > 1.0 - 1e-9 && found.runner_up < 0.9,
        "{found:?}"
    );
    assert!(found.printed > 10 && found.printed <= overlap, "{found:?}");
    assert_axis(&pair, axis);

    let again = (taken_again(&pair.0, 0.9, 1), taken_again(&pair.1, 1.0, 2));
    let found = find(&again, axis).expect("an overlap in other light");
    assert_eq!((found.overlap, found.drift), (overlap, i64::from(drift)));
    assert!((0.85..0.9999).contains(&found.likeness), "{found:?}");
    assert_axis(&again, axis);
}

/// Large strips are searched at a smaller size first.
#[rstest]
#[case::down(Vertical, (1500, 2400), 411, 31)]
#[case::to_the_right(Horizontal, (2400, 1500), 187, 0)]
fn large_strips_are_joined_to_the_pixel(
    #[case] axis: OverlapAxis,
    #[case] (w, h): (u32, u32),
    #[case] overlap: u32,
    #[case] drift: u32,
) {
    let rows = invoice(h / ROW + 1, 5);
    let page = RgbaImage::from_fn(w, h, |x, y| {
        let is_dot = printed(&rows, f64::from(x) / 5.4, f64::from(y) / 5.4);
        gray(if is_dot { 40 } else { 245 })
    });
    let found = find(&cut(&page, axis, overlap, drift), axis).expect("an overlap");
    assert_eq!((found.overlap, found.drift), (overlap, i64::from(drift)));
}

/// Small strips are compared at full size at once.
#[test]
fn small_strips_are_joined_to_the_pixel() {
    let page = crop_imm(&page(&invoice(10, 1)), 0, 0, 200, 192).to_image();
    let found = find(&cut(&page, Vertical, 48, 2), Vertical).expect("an overlap");
    assert_eq!((found.overlap, found.drift), (48, 2));
}

/// The page of the comparison with OpenCV: 64 lines of 110 characters, each of 5x7 random dots, a rule under every 12th
/// line, and a margin of a twelfth on every side.
fn full_page((w, h): (u32, u32)) -> RgbaImage {
    let inside = |v: u32, n: u32| (n / 12..n - n / 12).contains(&v);
    let glyph = |column: u32, line: u32| {
        let mixed = (column.wrapping_mul(374_761))
            .wrapping_add(line.wrapping_mul(668_265))
            .wrapping_mul(1_274_126_177);
        mixed ^ (mixed >> 13)
    };
    RgbaImage::from_fn(w, h, |x, y| {
        let (column, line) = (x * 110 / w, y * 64 / h);
        let (dot_x, dot_y) = (x * 770 / w % 7, y * 704 / h % 11);
        let glyph = glyph(column, line);
        let is_dot = (glyph >> ((dot_x + dot_y * 5) % 27 + 3)) & 1 == 1;
        let is_ink = if line % 12 == 11 {
            dot_y == 5
        } else {
            dot_x < 5 && dot_y < 7 && !glyph.is_multiple_of(8) && is_dot
        };
        gray(if is_ink && inside(x, w) && inside(y, h) {
            40
        } else {
            235
        })
    })
}

/// The first search is at a sixteenth of the size, where a row of text is three pixels high and this overlap ends in the
/// middle of a pixel. There, dozens of overlaps that are off by whole rows score more than the true one.
#[test]
fn a_true_overlap_that_falls_between_two_pixels_of_the_first_search_is_found() {
    let pair = cut(&full_page((4000, 3000)), Vertical, 600, 3);
    let found = find(&pair, Vertical).expect("an overlap");
    assert_eq!((found.overlap, found.drift), (600, 3));
}

fn two_invoices() -> (RgbaImage, RgbaImage) {
    (page(&invoice(16, 1)), page(&invoice(16, 2)))
}

fn halves_that_only_touch() -> (RgbaImage, RgbaImage) {
    cut(&page(&invoice(32, 1)), Vertical, 0, 0)
}

/// One row of print over and over: every row of it fits every other.
fn the_same_row() -> (RgbaImage, RgbaImage) {
    let row = invoice(1, 1).remove(0);
    cut(&page(&vec![row; 32]), Vertical, 130, 0)
}

/// The same four goods bought again and again: the overlap could be one block shorter or longer.
fn the_same_goods() -> (RgbaImage, RgbaImage) {
    let rows: Vec<String> = (0..32).map(|i| invoice(4, 1).remove(i % 4)).collect();
    cut(&page(&rows), Vertical, 130, 0)
}

/// Bars along the axis look the same at every overlap.
fn stripes() -> (RgbaImage, RgbaImage) {
    let bars = RgbaImage::from_fn(400, 600, |x, _| {
        gray(if hash(x / 9, 0) % 2 == 0 { 40 } else { 245 })
    });
    cut(&bars, Vertical, 100, 0)
}

/// Two photos of different pages on a dark table, with nothing but the slanted edge of the paper where they could overlap.
fn edge_of_a_table() -> (RgbaImage, RgbaImage) {
    let photo = |seed| {
        let mut photo = with_margins(&page(&invoice(8, seed)), 30, 300);
        for (x, y, pixel) in photo.enumerate_pixels_mut() {
            if x < 25 + y / 40 {
                *pixel = gray(90);
            }
        }
        photo
    };
    (photo(1), photo(2))
}

/// Print that ends long before the cut, on paper that goes on.
fn blank_ends() -> (RgbaImage, RgbaImage) {
    let paper = with_margins(&page(&invoice(8, 1)), 0, 400);
    let part = |y| crop_imm(&paper, 0, y, paper.width(), 576).to_image();
    (part(400), part(0))
}

/// All that both show is one rule across the page.
fn one_rule() -> (RgbaImage, RgbaImage) {
    let mut paper = RgbaImage::from_pixel(400, 600, gray(245));
    (30..370).for_each(|x| paper.put_pixel(x, 300, gray(40)));
    (100..300).for_each(|x| paper.put_pixel(x, 20, gray(40)));
    cut(&paper, Vertical, 100, 0)
}

fn slivers() -> (RgbaImage, RgbaImage) {
    let sliver = RgbaImage::from_pixel(200, 12, gray(245));
    (sliver.clone(), sliver)
}

fn nothing() -> (RgbaImage, RgbaImage) {
    (RgbaImage::new(0, 100), RgbaImage::new(0, 100))
}

#[rstest]
#[case::different_documents(two_invoices(), NoOverlap)]
#[case::halves_that_only_touch(halves_that_only_touch(), NoOverlap)]
#[case::the_same_row(the_same_row(), Ambiguous)]
#[case::the_same_goods(the_same_goods(), Ambiguous)]
#[case::stripes(stripes(), Ambiguous)]
#[case::edge_of_a_table(edge_of_a_table(), Ambiguous)]
#[case::blank_ends(blank_ends(), Blank)]
#[case::one_rule(one_rule(), NoOverlap)]
#[case::slivers(slivers(), TooSmall)]
#[case::nothing(nothing(), TooSmall)]
fn what_is_no_proof_is_refused(
    #[case] pair: (RgbaImage, RgbaImage),
    #[case] refusal: OverlapRefusal,
) {
    assert_eq!(find(&pair, Vertical), Err(refusal));
    if !matches!(refusal, TooSmall) {
        let again = (taken_again(&pair.0, 0.9, 1), taken_again(&pair.1, 1.0, 2));
        assert_eq!(find(&again, Vertical), Err(refusal), "in other light");
        assert!(find(&pair, Horizontal).is_err(), "along the other axis");
    }
}

/// The longer overlap has more print, but is not equal.
#[test]
fn equal_print_wins_against_print_that_is_only_alike() {
    let mut rows = invoice(32, 1);
    for i in 12..32 {
        rows[i] = format!("{}{}", &rows[i % 5][..41], i % 10);
    }
    let pair = cut(&page(&rows), Vertical, 3 * ROW, 0);
    let found = find(&pair, Vertical).expect("an overlap");
    assert_eq!((found.overlap, found.drift), (3 * ROW, 0));
}
