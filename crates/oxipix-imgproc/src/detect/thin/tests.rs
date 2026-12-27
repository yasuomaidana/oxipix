use super::*;
use crate::rows::with_min_elements;
use crate::testing::noise;
use rstest::rstest;

const ALL: ThinOptions = ThinOptions {
    margin: 0,
    min_area: 0,
    limit: None,
};

/// A mask of the pixels for which `inside` is true.
fn mask(w: u32, h: u32, inside: impl Fn(i64, i64) -> bool) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        Luma([if inside(x.into(), y.into()) { 255 } else { 0 }])
    })
}

/// The pixels of a rectangle `(left, top, width, height)`.
fn within(rect: (i64, i64, i64, i64), x: i64, y: i64) -> bool {
    (rect.0..rect.0 + rect.2).contains(&x) && (rect.1..rect.1 + rect.3).contains(&y)
}

fn thin(mask: &GrayImage, width: f32) -> ThinReport {
    thin_regions(mask, width, &ALL)
}

/// The width reported for an upright bar or gap of `w` pixels.
fn measured(w: i64) -> f32 {
    (2 * ((w + 1) / 2) - 1) as f32
}

/// Every width `t` of a disc from 2 to 40, with the widths `w` of a shape from 1 to 64 that are within 2 of it and an
/// eighth of the others.
fn sweep() -> impl Iterator<Item = (i64, i64)> {
    let pairs = (2i64..=40).flat_map(|t| (1..=64).map(move |w| (t, w)));
    pairs.filter(|(t, w)| (w - t).abs() <= 2 || (w + t) % 8 == 0)
}

/// Exactly one region of `w` pixels if that is thinner than `t`, else none.
fn assert_one(regions: &[ThinRegion], w: i64, t: i64) {
    let expected = Some(measured(w)).filter(|width| *width < t as f32);
    let found: Vec<f32> = regions.iter().map(|r| r.width).collect();
    assert_eq!(
        found,
        expected.into_iter().collect::<Vec<_>>(),
        "w {w}, t {t}"
    );
}

/// Criterion: an upright bar W pixels wide is reported exactly when W is below t, within one pixel, with a width within
/// one pixel of W, and the reported place lies on the bar.
#[test]
fn an_upright_bar_is_thin_below_the_width() {
    for (t, w) in sweep() {
        let bar = (3, 3, w, w.max(t) + 5);
        let img = mask(w as u32 + 6, bar.3 as u32 + 6, |x, y| within(bar, x, y));
        let report = thin(&img, t as f32);
        assert_one(&report.foreground, w, t);
        assert!(report.background.is_empty(), "w {w}, t {t}");
        for region in report.foreground {
            assert_eq!(region.area, (bar.2 * bar.3) as u32);
            assert_eq!(region.bbox, (3, 3, bar.2 as u32, bar.3 as u32));
            assert_eq!(region.location.0, 3 + (w as u32 - 1) / 2);
        }
    }
}

/// Criterion: the same for a bar at 45 degrees.
#[test]
fn a_diagonal_bar_is_thin_below_the_width_within_one_pixel() {
    for (t, w) in sweep() {
        let half = ((w.max(t) + 8) as f64, w as f64 / 2.0);
        let side = (1.5 * (half.0 + half.1)) as u32 + 4;
        let centre = f64::from(side) / 2.0 + 0.3;
        let img = mask(side, side, |x, y| {
            let (dx, dy) = (x as f64 - centre, y as f64 - centre);
            let (along, across) = ((dx + dy) / 2f64.sqrt(), (dx - dy) / 2f64.sqrt());
            along.abs() <= half.0 && across.abs() <= half.1
        });
        let found = thin(&img, t as f32).foreground;
        // The bar holds the diagonals `|x - y| <= w / sqrt(2)`, which are up to 0.7 pixels wider than `w`.
        assert!(w >= t - 1 || found.len() == 1, "w {w}, t {t}");
        assert!(w < t || found.is_empty(), "w {w}, t {t}");
        assert!(found.iter().all(|r| (r.width - w as f32).abs() <= 1.0
            && img.get_pixel(r.location.0, r.location.1).0[0] != 0));
    }
}

/// Criterion: two bars with a gap of G pixels give one background region exactly when G is below t, within one pixel,
/// with a width within one pixel of G; also when the gap is open at one end only.
#[rstest]
fn a_gap_is_thin_below_the_width(#[values(false, true)] closed: bool) {
    for (t, w) in sweep() {
        let (thick, long) = (t + 2, 3 * t + 5);
        let shape = (3, 3, w + 2 * thick, long);
        let top = 3 + if closed { thick } else { 0 };
        let gap = (3 + thick, top, w, long);
        let img = mask(shape.2 as u32 + 6, long as u32 + 6, |x, y| {
            within(shape, x, y) && !within(gap, x, y)
        });
        let report = thin(&img, t as f32);
        assert_one(&report.background, w, t);
        assert!(report.foreground.is_empty(), "w {w}, t {t}");
        let place = report.background.first().map(|r| r.location);
        assert!(place.is_none_or(|(x, y)| within(gap, x.into(), y.into())));
    }
}

/// Criterion: a square larger than t gives no region, at its corners or elsewhere. The picture has 40 x 30 pixels.
#[rstest]
#[case::empty(|_, _| false)]
#[case::full(|_, _| true)]
#[case::square(|x, y| within((10, 5, 20, 20), x, y))]
#[case::square_in_a_corner(|x, y| within((0, 0, 20, 20), x, y))]
#[case::diamond(|x: i64, y: i64| (x - 20).abs() + (y - 15).abs() <= 13)]
#[case::two_squares_far_apart(|x, y| within((2, 8, 12, 12), x, y) || within((26, 8, 12, 12), x, y))]
#[case::strips_of_background_beside_the_frame(|x, y| within((5, 3, 31, 25), x, y))]
fn nothing_is_thin(
    #[case] inside: fn(i64, i64) -> bool,
    #[values(0.5, 1.0, 3.0, 8.0, 11.0)] t: f32,
) {
    assert_eq!(thin(&mask(40, 30, inside), t), ThinReport::default());
}

/// Criterion: a disc of diameter D above t gives nothing, one below t gives one region of width D, within one pixel. An
/// even D measures up to 2.4 pixels less, because no pixel lies at the centre.
#[test]
fn a_spot_is_thin_below_the_width_within_one_pixel() {
    for (t, d) in sweep() {
        let centre = (d + 5) as f64 / 2.0;
        let img = mask(d as u32 + 6, d as u32 + 6, |x, y| {
            (x as f64 - centre).hypot(y as f64 - centre) < d as f64 / 2.0
        });
        let found = thin(&img, t as f32).foreground;
        assert!(d >= t || found.len() == 1, "d {d}, t {t}");
        assert!(d <= t + 1 || found.is_empty(), "d {d}, t {t}");
        let tolerance = if d % 2 == 1 { 1.0 } else { 2.4 };
        assert!(
            found
                .iter()
                .all(|r| (r.width - d as f32).abs() <= tolerance),
            "d {d}, t {t}"
        );
    }
}

/// Criterion: a triangle with a corner of 30 degrees gives one region at that corner. The other two have 75 degrees.
#[test]
fn a_sharp_corner_is_one_thin_region() {
    let slope = 15f64.to_radians().tan();
    let img = mask(120, 80, |x, y| {
        (5..=110).contains(&x) && ((y - 40) as f64).abs() <= (x - 5) as f64 * slope
    });
    let report = thin(&img, 8.0);
    assert_eq!(report.foreground.len(), 1);
    assert!(report.background.is_empty());
    let tip = report.foreground[0];
    assert_eq!((tip.bbox.0, tip.bbox.1 + tip.bbox.3 / 2), (5, 40));
    assert!(tip.width < 8.0 && tip.bbox.2 < 20);
}

/// Two thick parts joined by a bridge 3 pixels high: as long as the tip of a corner may be, it is not reported.
#[rstest]
#[case::short(5, 0)]
#[case::long(10, 1)]
fn a_bridge_is_reported_from_half_the_width_on(#[case] long: i64, #[case] regions: usize) {
    let img = mask(70, 40, |x, y| {
        let bridge = within((25, 18, long, 3), x, y);
        bridge || within((5, 9, 20, 21), x, y) || within((25 + long, 9, 20, 21), x, y)
    });
    let found = thin(&img, 9.0).foreground;
    assert_eq!(found.len(), regions);
    assert!(found.iter().all(|r| r.width == 3.0));
}

/// Criterion: a bar of 3 x 12 pixels that joins two squares of 20 pixels is one region of width 3 for t = 6.
#[test]
fn a_bridge_between_squares_has_its_own_width() {
    let img = mask(72, 40, |x, y| {
        let squares = within((10, 10, 20, 20), x, y) || within((42, 10, 20, 20), x, y);
        squares || within((30, 18, 12, 3), x, y)
    });
    let report = thin(&img, 6.0);
    assert_eq!(report.foreground.len(), 1);
    assert_eq!(report.foreground[0].width, 3.0);
    assert!(report.background.is_empty());
}

/// A bar of 3 pixels that widens by one pixel per column into a block. The region reaches into the join, 7 pixels high,
/// where the distance is largest (4.66 pixels wide), but the width is taken at the counting pixels only: the bar's.
#[test]
fn a_rounded_join_does_not_widen_a_bar() {
    let img = mask(90, 60, |x, y| {
        let half = 1 + (x - 29).max(0) / 2;
        (5..80).contains(&x) && (y - 30).abs() <= half.min(20)
    });
    let found = thin(&img, 9.0).foreground;
    assert_eq!(found.len(), 1);
    let ThinRegion {
        width,
        location,
        bbox,
        ..
    } = found[0];
    assert_eq!((width, location, bbox), (3.0, (6, 30), (5, 27, 29, 7)));
}

/// A stub 5 pixels wide on a block: only the pixels near its end count while it is short, so it measures less than 5.
#[rstest]
#[case(5, &[])]
#[case(6, &[1.0])]
#[case(7, &[3.0])]
#[case(8, &[5.0])]
#[case(30, &[5.0])]
fn a_short_stub_is_measured_near_its_end(#[case] long: i64, #[case] expected: &[f32]) {
    let img = mask(90, 80, |x, y| {
        within((10, 10, 40, 60), x, y) || within((50, 36, long, 5), x, y)
    });
    let found: Vec<f32> = thin(&img, 6.0).foreground.iter().map(|r| r.width).collect();
    assert_eq!(found, expected);
}

/// The frame cuts a shape off: bars along it and up to it have the width that is in the picture.
#[rstest]
#[case::along_the_left(|x, _| x < 4, 3.0, 120)]
#[case::along_the_bottom(|_, y| y >= 25, 5.0, 200)]
#[case::from_frame_to_frame(|x, _| (20..23).contains(&x), 3.0, 90)]
#[case::one_pixel_in_the_corner(|x, y| x + y == 0, 1.0, 1)]
#[case::a_diagonal_line(|x, y| x == y, 1.0, 30)]
fn a_shape_ends_at_the_frame(
    #[case] inside: fn(i64, i64) -> bool,
    #[case] width: f32,
    #[case] area: u32,
) {
    let report = thin(&mask(40, 30, inside), 9.0);
    let found: Vec<(f32, u32)> = report
        .foreground
        .iter()
        .map(|r| (r.width, r.area))
        .collect();
    assert_eq!(found, [(width, area)]);
    assert!(report.background.is_empty());
}

/// Criterion of the options: a region below the least area is not in the report.
///
/// Upright bars of 5, 1 and 3 pixels, 20 high, the first one beside the frame, and a spot of one pixel.
fn bars() -> GrayImage {
    mask(80, 30, |x, y| {
        let bars = [(0, 5, 5, 20), (25, 5, 1, 20), (50, 5, 3, 20), (70, 5, 1, 1)];
        bars.iter().any(|bar| within(*bar, x, y))
    })
}

#[rstest]
#[case::all(ALL, &[(1.0, 25), (1.0, 70), (3.0, 51), (5.0, 2)])]
#[case::minimum_area(ThinOptions { min_area: 20, ..ALL }, &[(1.0, 25), (3.0, 51), (5.0, 2)])]
#[case::one_more(ThinOptions { min_area: 21, ..ALL }, &[(3.0, 51), (5.0, 2)])]
#[case::limit(ThinOptions { limit: Some(2), ..ALL }, &[(1.0, 25), (1.0, 70)])]
#[case::area_before_limit(ThinOptions { limit: Some(2), min_area: 20, ..ALL }, &[(1.0, 25), (3.0, 51)])]
#[case::none(ThinOptions { limit: Some(0), ..ALL }, &[])]
#[case::margin(ThinOptions { margin: 5, ..ALL }, &[(1.0, 25), (1.0, 70), (3.0, 51)])]
#[case::margin_over_a_row(ThinOptions { margin: 6, ..ALL }, &[(1.0, 25), (3.0, 51)])]
#[case::margin_of_everything(ThinOptions { margin: u32::MAX, ..ALL }, &[])]
fn options_choose_from_the_thinnest_on(
    #[case] options: ThinOptions,
    #[case] expected: &[(f32, u32)],
) {
    let found = thin_regions(&bars(), 9.0, &options).foreground;
    let found: Vec<(f32, u32)> = found.iter().map(|r| (r.width, r.location.0)).collect();
    assert_eq!(found, expected);
}

/// Pixels of `side` that no disc covers, by trying every centre up to `reach` pixels outside the frame.
fn uncovered(side: impl Fn(i64, i64) -> bool, size: (i64, i64), radius: f32) -> Vec<(i64, i64)> {
    let r = radius.floor() as i64;
    let disc: Vec<(i64, i64)> = (-r..=r)
        .flat_map(|y| (-r..=r).map(move |x| (x, y)))
        .filter(|(x, y)| (x * x + y * y) as f32 <= radius * radius)
        .collect();
    let fits = |x: i64, y: i64| disc.iter().all(|(dx, dy)| side(x + dx, y + dy));
    (0..size.1)
        .flat_map(|y| (0..size.0).map(move |x| (x, y)))
        .filter(|(x, y)| side(*x, *y) && !disc.iter().any(|(dx, dy)| fits(x + dx, y + dy)))
        .collect()
}

#[rstest]
fn the_uncovered_pixels_are_those_of_an_opening_by_a_disc(
    #[values(2.0, 3.0, 4.5, 7.0)] t: f32,
    #[values(true, false)] foreground: bool,
) {
    let picture = crate::blur::box_blur(&noise(37, 29, 5), 2);
    let img = crate::threshold::threshold_binary(&picture, 127);
    let inside = |x: i64, y: i64| {
        let framed = (0..37).contains(&x) && (0..29).contains(&y);
        (framed && img.get_pixel(x as u32, y as u32).0[0] != 0) == foreground
    };
    let radius = t / 2.0;
    let side = Side::new(&img, foreground, radius.ceil() as u32);
    let (depth, away) = side.distances(radius);
    let found: Vec<(i64, i64)> = (0..29)
        .flat_map(|y| (0..37).map(move |x| (x, y)))
        .filter(|(x, y)| {
            let i = side.index(*x as u32, *y as u32);
            // The other side is never farther than half the width: gaps need no search far from the mask.
            assert!(away[i] <= radius || depth[i] <= radius);
            depth[i] > 0.0 && away[i] > radius
        })
        .collect();
    assert!(!found.is_empty());
    assert_eq!(found, uncovered(inside, (37, 29), radius));
}

/// Criterion: equal inputs give identical reports.
#[test]
fn one_thread_and_many_give_the_same_report() {
    let picture = crate::blur::box_blur(&noise(150, 130, 9), 2);
    let img = crate::threshold::threshold_binary(&picture, 127);
    let run = |min| with_min_elements(min, || thin(&img, 9.0));
    let report = run(0);
    assert!(!report.foreground.is_empty() && !report.background.is_empty());
    assert_eq!(report, run(usize::MAX));
}

#[rstest]
fn a_picture_without_pixels_has_no_regions(#[values((0, 0), (0, 5), (5, 0))] size: (u32, u32)) {
    let img = GrayImage::new(size.0, size.1);
    assert_eq!(thin(&img, 5.0), ThinReport::default());
}

#[rstest]
#[should_panic(expected = "the width must be above 0 and at most 65536")]
fn a_width_that_is_none_panics(#[values(0.0, -1.0, 65_537.0, f32::INFINITY, f32::NAN)] t: f32) {
    let _ = thin(&bars(), t);
}
