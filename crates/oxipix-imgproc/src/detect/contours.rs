//! Contours with hierarchy (`findContours`) and polygon simplification (`approxPolyDP`).
//!
//! Borders are found with the Suzuki-Abe algorithm that OpenCV uses: one raster scan over a copy of the picture
//! with a one-pixel zero frame (so neighbour lookups never leave the buffer), following each new border pixel
//! by pixel with a table of the eight neighbour offsets and marking the pixels it has seen. A filled shape
//! therefore gives one outer contour, and a ring gives an outer contour with a hole contour as its child.
//! Every non-zero pixel of the input is foreground.

mod polygon;
mod trace;

use image::GrayImage;
pub use polygon::approx_poly_dp;
use trace::{Found, Label, Labels, outermost};

/// Which borders [`find_contours`] returns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retrieval {
    /// Only the outermost outer borders (OpenCV's `RETR_EXTERNAL`); `parent` is always `None`.
    External,
    /// Every outer border and every hole, with `parent` giving the hierarchy (OpenCV's `RETR_TREE`).
    Tree,
}

/// One border of the foreground.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Contour {
    /// Border pixels `(x, y)` in the order they are followed.
    pub points: Vec<(i32, i32)>,
    /// `true` for the border of a hole, `false` for the outside border of a shape.
    pub is_hole: bool,
    /// Index in the returned `Vec` of the border that encloses this one, or `None` at the top level.
    pub parent: Option<usize>,
}

/// Finds the borders of the non-zero pixels of `image`.
///
/// Returns every border for [`Retrieval::Tree`] (outer borders and holes, each with the index of its parent), or
/// just the outermost outer borders for [`Retrieval::External`]. Borders come in the order their first pixel is
/// met in a raster scan. A single isolated pixel is a border of one point.
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::contours::{Retrieval, find_contours};
///
/// let mut img = GrayImage::new(12, 12);
/// for y in 2..9 {
///     for x in 3..10 {
///         img.put_pixel(x, y, Luma([255]));
///     }
/// }
/// let found = find_contours(&img, Retrieval::External);
/// assert_eq!(found.len(), 1);
/// assert_eq!(found[0].points.len(), 24);
/// ```
#[must_use]
pub fn find_contours(image: &GrayImage, retrieval: Retrieval) -> Vec<Contour> {
    if retrieval == Retrieval::External {
        return outermost(image);
    }
    let mut found = Found::new();
    let rows = 1..image.height() as usize + 1;
    // 16-bit labels halve the label image; a picture with too many borders for them carries on in 32 bits.
    let mut narrow = Labels::<i16>::new(image);
    if let Some(full) = scan(&mut found, &mut narrow, rows.clone()) {
        scan(&mut found, &mut narrow.widen(), full..rows.end);
    }
    found.contours
}

/// Scans `rows` of `labels`, stopping before the first row whose borders might not fit `L` and returning it.
fn scan<L: Label>(
    found: &mut Found,
    labels: &mut Labels<L>,
    mut rows: std::ops::Range<usize>,
) -> Option<usize> {
    let stride = labels.stride();
    rows.find(|&y| {
        let fits = found.fits::<L>(stride);
        if fits {
            found.row(labels, y);
        }
        !fits
    })
}

/// Area enclosed by the polygon through `points` (shoelace formula, like `contourArea`). Points are pixel
/// centres, so the area of a traced filled rectangle is `(w - 1) * (h - 1)`.
#[must_use]
pub fn contour_area(points: &[(i32, i32)]) -> f64 {
    let twice: i64 = points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .map(|(a, b)| i64::from(a.0) * i64::from(b.1) - i64::from(b.0) * i64::from(a.1))
        .sum();
    twice.abs() as f64 / 2.0
}

/// Smallest axis-aligned box `(min_x, min_y, max_x, max_y)` holding `points`, or `None` when there are none.
#[must_use]
pub fn bounding_rect(points: &[(i32, i32)]) -> Option<(i32, i32, i32, i32)> {
    let first = *points.first()?;
    Some(
        points
            .iter()
            .fold((first.0, first.1, first.0, first.1), |r, p| {
                (r.0.min(p.0), r.1.min(p.1), r.2.max(p.0), r.3.max(p.1))
            }),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::Luma;
    use imageproc::contours::find_contours as reference;
    use rstest::rstest;

    fn filled(img: &mut GrayImage, (x0, y0, x1, y1): (u32, u32, u32, u32)) {
        for y in y0..y1 {
            for x in x0..x1 {
                img.put_pixel(x, y, Luma([255]));
            }
        }
    }

    fn ring(img: &mut GrayImage, outer: (u32, u32, u32, u32), thickness: u32) {
        filled(img, outer);
        let (x0, y0, x1, y1) = outer;
        let mut hole = GrayImage::new(img.width(), img.height());
        filled(
            &mut hole,
            (
                x0 + thickness,
                y0 + thickness,
                x1 - thickness,
                y1 - thickness,
            ),
        );
        for (p, q) in img.pixels_mut().zip(hole.pixels()) {
            if q.0[0] != 0 {
                p.0[0] = 0;
            }
        }
    }

    #[test]
    fn a_filled_rectangle_is_one_outer_contour() {
        let mut img = GrayImage::new(20, 16);
        filled(&mut img, (4, 3, 15, 11));
        for retrieval in [Retrieval::External, Retrieval::Tree] {
            let found = find_contours(&img, retrieval);
            assert_eq!(found.len(), 1);
            assert!(!found[0].is_hole && found[0].parent.is_none());
            assert_eq!(found[0].points.len(), 2 * 10 + 2 * 7);
            assert_eq!(bounding_rect(&found[0].points), Some((4, 3, 14, 10)));
            assert_eq!(contour_area(&found[0].points), 70.0);
        }
    }

    #[test]
    fn a_ring_has_an_outer_contour_and_a_hole_child() {
        let mut img = GrayImage::new(30, 30);
        ring(&mut img, (4, 4, 26, 26), 1);
        let tree = find_contours(&img, Retrieval::Tree);
        assert_eq!(tree.len(), 2);
        assert!(!tree[0].is_hole && tree[0].parent.is_none());
        assert!(tree[1].is_hole && tree[1].parent == Some(0));
        let external = find_contours(&img, Retrieval::External);
        assert_eq!(external.len(), 1);
        assert_eq!(external[0].points, tree[0].points);
    }

    #[test]
    fn nesting_follows_the_hierarchy_and_external_skips_what_is_inside() {
        let mut img = GrayImage::new(40, 40);
        ring(&mut img, (2, 2, 38, 38), 3);
        filled(&mut img, (14, 14, 24, 24));
        filled(&mut img, (28, 28, 31, 31));
        let tree = find_contours(&img, Retrieval::Tree);
        let parents: Vec<_> = tree.iter().map(|c| (c.is_hole, c.parent)).collect();
        assert_eq!(
            parents,
            [
                (false, None),
                (true, Some(0)),
                (false, Some(1)),
                (false, Some(1))
            ]
        );
        assert_eq!(find_contours(&img, Retrieval::External).len(), 1);
    }

    #[test]
    fn single_pixels_empty_and_zero_sized_pictures() {
        let mut img = GrayImage::new(5, 5);
        img.put_pixel(2, 2, Luma([9]));
        let found = find_contours(&img, Retrieval::Tree);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].points, [(2, 2)]);
        assert!(find_contours(&GrayImage::new(6, 6), Retrieval::Tree).is_empty());
        assert!(find_contours(&GrayImage::new(0, 0), Retrieval::Tree).is_empty());
    }

    #[test]
    fn shapes_touching_the_picture_edge_are_followed() {
        let mut img = GrayImage::new(8, 8);
        filled(&mut img, (0, 0, 8, 8));
        let found = find_contours(&img, Retrieval::External);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].points.len(), 28);
    }

    #[test]
    fn contours_match_imageproc_on_random_pictures() {
        for seed in 0..12 {
            let img = noise(37, 29, seed);
            let bin = GrayImage::from_fn(37, 29, |x, y| {
                Luma([u8::from(img.get_pixel(x, y).0[0] > 150) * 255])
            });
            let ours = find_contours(&bin, Retrieval::Tree);
            let theirs = reference::<i32>(&bin);
            assert_eq!(ours.len(), theirs.len(), "seed {seed}");
            let key = |mut pts: Vec<(i32, i32)>| {
                pts.sort_unstable();
                pts
            };
            let mut a: Vec<_> = ours.iter().map(|c| key(c.points.clone())).collect();
            let mut b: Vec<_> = theirs
                .iter()
                .map(|c| key(c.points.iter().map(|p| (p.x, p.y)).collect()))
                .collect();
            a.sort();
            b.sort();
            assert_eq!(a, b, "seed {seed}");
        }
    }

    /// `External` skips holes instead of numbering them; it must return exactly the parentless borders of `Tree`.
    #[test]
    fn external_is_the_top_level_of_the_tree() {
        for seed in 0..60 {
            let (w, h) = (1 + seed * 7 % 61, 1 + seed * 5 % 43);
            let samples = noise(w, h, seed);
            for threshold in [40, 90, 128, 170, 215] {
                let bin = GrayImage::from_fn(w, h, |x, y| {
                    Luma([u8::from(samples.get_pixel(x, y).0[0] < threshold)])
                });
                let mut top = find_contours(&bin, Retrieval::Tree);
                top.retain(|c| c.parent.is_none());
                assert!(top.iter().all(|c| !c.is_hole));
                assert_eq!(
                    find_contours(&bin, Retrieval::External),
                    top,
                    "seed {seed} threshold {threshold}"
                );
            }
        }
    }

    #[test]
    fn area_and_bounds_of_degenerate_inputs() {
        assert_eq!(contour_area(&[]), 0.0);
        assert_eq!(contour_area(&[(1, 1)]), 0.0);
        assert_eq!(contour_area(&[(0, 0), (4, 0), (4, 3), (0, 3)]), 12.0);
        assert_eq!(bounding_rect(&[]), None);
        assert_eq!(bounding_rect(&[(3, -2), (-1, 5)]), Some((-1, -2, 3, 5)));
    }

    #[test]
    fn polygons_lose_points_within_epsilon() {
        let side = |a: (i32, i32), d: (i32, i32)| [a, (a.0 + 5 * d.0, a.1 + 5 * d.1)];
        let square: Vec<_> = [
            ((0, 0), (1, 0)),
            ((10, 0), (0, 1)),
            ((10, 10), (-1, 0)),
            ((0, 10), (0, -1)),
        ]
        .into_iter()
        .flat_map(|(a, d)| side(a, d))
        .collect();
        assert_eq!(
            approx_poly_dp(&square, 1.0, true),
            [(0, 0), (10, 0), (10, 10), (0, 10)]
        );
        let wobble = [(0, 0), (4, 1), (8, 0), (12, 0)];
        assert_eq!(approx_poly_dp(&wobble, 2.0, false), [(0, 0), (12, 0)]);
        assert_eq!(approx_poly_dp(&wobble, 0.3, false), wobble);
        assert_eq!(
            approx_poly_dp(&[(1, 1), (2, 2)], 1.0, true),
            [(1, 1), (2, 2)]
        );
        let same = [(3, 3), (3, 3), (3, 3), (9, 9)];
        assert_eq!(approx_poly_dp(&same, 0.5, false).len(), 2);
    }

    #[test]
    fn a_traced_circle_simplifies_to_a_small_polygon() {
        let mut img = GrayImage::new(60, 60);
        for y in 0..60i32 {
            for x in 0..60i32 {
                if (x - 30).pow(2) + (y - 30).pow(2) <= 400 {
                    img.put_pixel(x as u32, y as u32, Luma([255]));
                }
            }
        }
        let c = &find_contours(&img, Retrieval::External)[0];
        let poly = approx_poly_dp(&c.points, 2.0, true);
        assert!(poly.len() < c.points.len() / 3 && poly.len() >= 8);
    }

    /// Textbook recursive Douglas-Peucker on the chain `a..=b` of `closed_path`, in floating point.
    fn reference_chain(
        path: &[(i32, i32)],
        (a, b): (usize, usize),
        epsilon: f64,
        keep: &mut [bool],
    ) {
        let (pa, pb) = (path[a], path[b]);
        let (dx, dy) = (
            f64::from(pb.0) - f64::from(pa.0),
            f64::from(pb.1) - f64::from(pa.1),
        );
        let distance = |p: (i32, i32)| {
            let (px, py) = (
                f64::from(p.0) - f64::from(pa.0),
                f64::from(p.1) - f64::from(pa.1),
            );
            if dx == 0.0 && dy == 0.0 {
                px.hypot(py)
            } else {
                (dx * py - dy * px).abs() / dx.hypot(dy)
            }
        };
        let far = (a + 1..b).fold((a, -1.0), |best, i| {
            let d = distance(path[i]);
            if d > best.1 { (i, d) } else { best }
        });
        if far.1 > epsilon {
            keep[far.0] = true;
            reference_chain(path, (a, far.0), epsilon, keep);
            reference_chain(path, (far.0, b), epsilon, keep);
        }
    }

    /// The open-chain answer of the reference.
    fn reference_open(path: &[(i32, i32)], epsilon: f64) -> Vec<(i32, i32)> {
        let mut keep = vec![false; path.len()];
        keep[0] = true;
        keep[path.len() - 1] = true;
        reference_chain(path, (0, path.len() - 1), epsilon, &mut keep);
        path.iter()
            .zip(keep)
            .filter_map(|(&p, k)| k.then_some(p))
            .collect()
    }

    /// Small, negative and large coordinates take the 32-bit or the 64-bit distance path; both must agree with
    /// the reference, also where a chain starts and ends on the same point.
    #[rstest]
    #[case::small(0, 40)]
    #[case::negative(-25, 40)]
    #[case::large(1_000_000, 40)]
    #[case::repeated_points(0, 3)]
    fn simplification_matches_the_reference(#[case] offset: i32, #[case] span: u32) {
        for seed in 0..20 {
            let samples = noise(60, 1, seed);
            let path: Vec<(i32, i32)> = samples
                .as_raw()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| {
                    let at = |v: u8| offset + (u32::from(v) % span) as i32;
                    (at(c[0]), at(c[1]))
                })
                .collect();
            // The same path ending where it started, so the outermost chord has no length.
            let looped: Vec<_> = path.iter().chain(&path[..1]).copied().collect();
            for epsilon in [0.0, 1.5, 6.0] {
                for chain in [&path, &looped] {
                    assert_eq!(
                        approx_poly_dp(chain, epsilon, false),
                        reference_open(chain, epsilon),
                        "seed {seed} epsilon {epsilon}"
                    );
                }
            }
        }
    }
}
