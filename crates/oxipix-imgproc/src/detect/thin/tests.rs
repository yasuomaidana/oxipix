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
    assert_eq!(
        widths(regions),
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

/// Criterion: a disc of diameter D below t gives one region, one of D at least t + 2 gives none; its width is at most D and
/// less than 2.5 pixels below it, wherever the centre lies. Away from the centre of a pixel a disc of
/// diameter 1 may hold no pixel at all.
#[test]
fn a_disc_is_thin_below_the_width() {
    let places = [(0.0, 0.0), (0.2, 0.0), (0.4, 0.4), (0.5, 0.0), (0.5, 0.5)];
    let discs = (1..=41).flat_map(|d| places.map(|place| (d, place)));
    for (d, (dx, dy)) in discs.filter(|(d, place)| *d > 1 || *place == (0.0, 0.0)) {
        let centre = (d / 2 + 3) as f64;
        let img = mask(d as u32 + 8, d as u32 + 8, |x, y| {
            (x as f64 - centre - dx).hypot(y as f64 - centre - dy) < d as f64 / 2.0
        });
        let found = thin(&img, (d + 1) as f32).foreground;
        assert_eq!(found.len(), 1, "d {d}, centre {dx} {dy}");
        let low = d as f32 - found[0].width;
        assert!((0.0..2.5).contains(&low), "d {d}, centre {dx} {dy}");
        let wider = thin(&img, (d - 2).max(1) as f32);
        assert!(wider.foreground.is_empty(), "d {d}, centre {dx} {dy}");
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

/// Criterion: a bar of 3 pixels that widens at 1 in 2 into a block, with a straight part of at least 7 pixels, has the width
/// 3 for t = 9; so has one that widens at 1 in 1, whatever t is. For t = 16 the widening is measured, however long the bar.
#[rstest]
#[case::one_in_two(2, 9.0, 7, 3.0)]
#[case::one_in_two_and_long(2, 9.0, 60, 3.0)]
#[case::one_in_one(1, 9.0, 7, 3.0)]
#[case::one_in_one_and_wide(1, 40.0, 14, 3.0)]
#[case::too_gradual_for_the_width(2, 16.0, 60, 7.246_211)]
fn a_bar_that_widens(
    #[case] columns: i64,
    #[case] t: f32,
    #[case] straight: i64,
    #[case] width: f32,
) {
    let img = mask(200, 130, |x, y| {
        let past = (x - 4 - straight).max(0);
        (5..190).contains(&x) && (y - 65).abs() <= (1 + (past + columns - 1) / columns).min(55)
    });
    assert_eq!(widths(&thin(&img, t).foreground), [width]);
}

/// The widths of the regions in their order.
fn widths(regions: &[ThinRegion]) -> Vec<f32> {
    regions.iter().map(|region| region.width).collect()
}

/// A stub on a block, `w` pixels wide and `long` pixels long.
fn stub(w: i64, long: i64) -> GrayImage {
    mask(110, 100, |x, y| {
        within((10, 15, 40, 70), x, y) || within((50, 40, long, w), x, y)
    })
}

/// The picture with foreground and background exchanged, in a frame of background.
fn negative(img: &GrayImage) -> GrayImage {
    let (w, h) = img.dimensions();
    mask(w, h, |x, y| {
        within((3, 3, i64::from(w) - 6, i64::from(h) - 6), x, y)
            && img.get_pixel(x as u32, y as u32).0[0] == 0
    })
}

/// Criterion: a stub 5 pixels wide is reported for t = 6 from a length of 6 on, with the width 5; one 9 wide for t = 12 from
/// a length of 7 on, with the width 7 at 7 and 9 from 8 on. The same as notches, in the background.
#[rstest]
#[case::five(5, 6.0, 6, 6)]
#[case::nine(9, 12.0, 7, 8)]
fn stubs_and_notches_have_their_width_from_a_length_on(
    #[case] w: i64,
    #[case] t: f32,
    #[case] reported: i64,
    #[case] exact: i64,
) {
    for long in (2..=14).chain([25, 40]) {
        let expected = match long {
            _ if long < reported => vec![],
            _ if long < exact => vec![7.0],
            _ => vec![w as f32],
        };
        let img = stub(w, long);
        assert_eq!(widths(&thin(&img, t).foreground), expected, "stub {long}");
        let gaps = thin(&negative(&img), t).background;
        assert_eq!(widths(&gaps), expected, "notch {long}");
    }
}

/// The shortest stub of a width that is reported, and the shortest bridge of 3 pixels between two blocks.
#[rstest]
#[case::thin(3, 12.0, 6)]
#[case::thin_for_a_wide_disc(6, 24.0, 9)]
#[case::nearly_as_wide(11, 12.0, 9)]
#[case::nearly_as_wide_as_a_wide_disc(23, 24.0, 16)]
fn a_short_stub_is_not_reported(#[case] w: i64, #[case] t: f32, #[case] shortest: i64) {
    let found = |long| thin(&stub(w, long), t).foreground.len();
    assert_eq!((found(shortest - 1), found(shortest)), (0, 1));
}

#[rstest]
#[case(6.0, 7)]
#[case(9.0, 7)]
#[case(12.0, 11)]
fn a_short_bridge_is_not_reported(#[case] t: f32, #[case] shortest: i64) {
    let found = |long| {
        let img = mask(110, 90, |x, y| {
            let blocks = within((10, 20, 40, 50), x, y) || within((50 + long, 20, 40, 50), x, y);
            blocks || within((50, 44, long, 3), x, y)
        });
        widths(&thin(&img, t).foreground)
    };
    assert_eq!((found(shortest - 1), found(shortest)), (vec![], vec![3.0]));
}

/// Criterion: a stub 9 pixels wide and 8 long, tilted by 11 degrees, reads more than 6 for t = 10, and never 1. Its deepest
/// counting pixel is a corner pixel with counting neighbours only, and the region is deeper beside them. When it is 6
/// long the distance grows slowly from the corner, but no deepest counting pixel lies among counting pixels only.
#[rstest]
#[case::the_distance_rises(8.0, 7.944_272)]
#[case::the_counting_pixels_end(6.0, 5.0)]
fn a_tilted_stub_is_not_measured_at_its_corner(#[case] long: f64, #[case] width: f32) {
    let (sin, cos) = 11f64.to_radians().sin_cos();
    let img = mask(90, 90, |x, y| {
        let (dx, dy) = (x as f64 - 42.3, y as f64 - 42.2);
        let (along, across) = (dx * cos + dy * sin, (dy * cos - dx * sin).abs());
        let block = (-26.0..0.0).contains(&along) && across < 26.0;
        block || ((0.0..long).contains(&along) && across <= 4.5)
    });
    assert_eq!(widths(&thin(&img, 10.0).foreground), [width]);
}

/// Criterion: a picture of 5 x 40 foreground pixels is one region of width 5 for t = 9.
#[test]
fn a_full_picture_is_a_shape() {
    let report = thin(&mask(5, 40, |_, _| true), 9.0);
    let whole = ThinRegion {
        width: 5.0,
        location: (2, 2),
        area: 200,
        bbox: (0, 0, 5, 40),
    };
    assert_eq!(report.foreground, [whole]);
    assert!(report.background.is_empty());
}

/// Criterion: a corner of 90 degrees is never reported, however it is turned; a tip of 45 degrees is; one of 60 degrees
/// depends on t.
#[rstest]
#[case::right(90.0, 2..=20, false)]
#[case::sharp(45.0, 2..=20, true)]
#[case::between_and_small(60.0, 2..=4, false)]
#[case::between(60.0, 5..=20, true)]
fn corners_are_reported_by_their_angle(
    #[case] degrees: f64,
    #[case] range: std::ops::RangeInclusive<i64>,
    #[case] reported: bool,
) {
    let half = (degrees / 2.0).to_radians();
    // The turned right angles; the sharp ones point to the left.
    let turns = if reported || degrees < 90.0 {
        vec![0.0]
    } else {
        vec![0.0, 9.0, 21.0, 30.0, 45.0]
    };
    for (t, turn) in range.flat_map(|t| turns.iter().map(move |turn| (t, *turn))) {
        let img = mask(130, 130, |x, y| {
            let (dx, dy) = ((x - 30) as f64, (y - 65) as f64);
            let angle = dy.atan2(dx) - f64::to_radians(turn);
            angle.abs() <= half + 1e-9 && dx.hypot(dy) < 80.0
        });
        let near = |r: &ThinRegion| r.bbox.0 < 32 && (50..80).contains(&r.bbox.1);
        let found = thin(&img, t as f32).foreground.iter().any(near);
        assert_eq!(found, reported, "t {t}, turned by {turn}");
    }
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

/// The report of one side of the edge by its definition: every distance is searched for, pixel by pixel.
fn by_definition(
    side: impl Fn(i64, i64) -> bool,
    size: (i64, i64),
    t: f32,
    margin: i64,
) -> Vec<(f32, (u32, u32))> {
    let reach = t.ceil() as i64;
    let area = |out: i64| {
        (-out..size.1 + out).flat_map(move |y| (-out..size.0 + out).map(move |x| (x, y)))
    };
    let nearest = |(x, y): (i64, i64), to: &[(i64, i64)]| {
        let squares = to.iter().map(|(u, v)| (x - u).pow(2) + (y - v).pow(2));
        squares.min().map_or(f32::INFINITY, |d| (d as f32).sqrt())
    };
    let other: Vec<_> = area(2 * reach).filter(|(x, y)| !side(*x, *y)).collect();
    let centres: Vec<_> = area(reach)
        .filter(|p| nearest(*p, &other) > t / 2.0)
        .collect();
    let inner = |x: i64, w: i64| x >= margin && x < w - margin;
    let left: Vec<_> = uncovered(&side, size, t / 2.0)
        .into_iter()
        .filter(|(x, y)| inner(*x, size.0) && inner(*y, size.1))
        .collect();
    let picture = mask(size.0 as u32, size.1 as u32, |x, y| left.contains(&(x, y)));
    let (labels, stats) = connected_components_with_stats(&picture, Connectivity::Eight);
    let mut found: Vec<(f32, (u32, u32))> = (1..=stats.len() as u32)
        .filter_map(|label| {
            let pixels: Vec<_> = left
                .iter()
                .filter(|(x, y)| labels[(y * size.0 + x) as usize] == label)
                .map(|p| {
                    (
                        *p,
                        nearest(*p, &other),
                        nearest(*p, &centres) - t / 2.0 > t / 4.0 + 1.0,
                    )
                })
                .collect();
            width_by_definition(&pixels)
        })
        .collect();
    found.sort_by(|a, b| a.0.total_cmp(&b.0));
    found
}

/// A pixel of a region, its distance from the other side, and whether it counts.
type Pixel = ((i64, i64), f32, bool);

/// The pixels of `region` that touch a pixel of it that counts (or that does not).
fn touching(region: &[Pixel], counts: bool) -> Vec<Pixel> {
    let near = |a: (i64, i64), b: (i64, i64)| (a.0 - b.0).abs().max((a.1 - b.1).abs()) == 1;
    let others: Vec<_> = region.iter().filter(|q| q.2 == counts).collect();
    let touches = |p: &&Pixel| others.iter().any(|q| near(p.0, q.0));
    region.iter().filter(touches).copied().collect()
}

/// Width and place of a region from its pixels in reading order.
fn width_by_definition(region: &[Pixel]) -> Option<(f32, (u32, u32))> {
    let largest = |pixels: &[Pixel]| pixels.iter().map(|p| p.1).max_by(f32::total_cmp);
    let (counting, rest): (Vec<Pixel>, Vec<Pixel>) = region.iter().partition(|p| p.2);
    let m = largest(&counting)?;
    let at_m = |pixels: &[Pixel]| pixels.iter().filter(|p| p.2 && p.1 == m).count();
    let mut beside = touching(region, true);
    beside.retain(|p| rest.contains(p));
    let rises = largest(&beside).is_some_and(|b| b > m + 0.75);
    let from = if rises || at_m(&touching(region, false)) == at_m(region) {
        region
    } else {
        &counting
    };
    let top = largest(from)?;
    let (place, ..) = from.iter().find(|p| p.1 == top)?;
    Some((2.0 * top - 1.0, (place.0 as u32, place.1 as u32)))
}

/// Criterion: a fractional t, and a margin above 0, follow the definition of the width too.
#[rstest]
fn regions_are_measured_as_defined(
    #[values(4.5, 6.0, 7.3)] t: f32,
    #[values(0, 4)] margin: u32,
    #[values(5, 8)] seed: u32,
) {
    let picture = crate::blur::box_blur(&noise(41, 37, seed), 2);
    let img = crate::threshold::threshold_binary(&picture, 127);
    let options = ThinOptions { margin, ..ALL };
    let report = thin_regions(&img, t, &options);
    for (regions, foreground) in [(report.foreground, true), (report.background, false)] {
        let side = |x: i64, y: i64| {
            let framed = (0..41).contains(&x) && (0..37).contains(&y);
            (framed && img.get_pixel(x as u32, y as u32).0[0] != 0) == foreground
        };
        let found: Vec<_> = regions.iter().map(|r| (r.width, r.location)).collect();
        assert!(!found.is_empty());
        assert_eq!(found, by_definition(side, (41, 37), t, margin.into()));
    }
}

/// The margin leaves two rows of a stub of 5. Their distances are still those in the whole picture.
#[rstest]
#[case::none(0, 5.0, (40, 5))]
#[case::across_the_stub(43, 3.0, (43, 2))]
#[case::one_row(44, 1.0, (44, 1))]
fn a_margin_is_taken_off_before_the_width(
    #[case] margin: u32,
    #[case] width: f32,
    #[case] rows: (u32, u32),
) {
    let options = ThinOptions { margin, ..ALL };
    let found = thin_regions(&stub(5, 12), 6.5, &options).foreground;
    assert_eq!(widths(&found), [width]);
    assert_eq!((found[0].bbox.1, found[0].bbox.3), rows);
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
