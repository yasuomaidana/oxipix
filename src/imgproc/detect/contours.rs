//! Contours with hierarchy (`findContours`) and polygon simplification (`approxPolyDP`).
//!
//! Borders are found with the Suzuki-Abe algorithm that OpenCV uses: one raster scan over a copy of the picture
//! with a one-pixel zero frame (so neighbour lookups never leave the buffer), following each new border pixel
//! by pixel with a table of the eight neighbour offsets and marking the pixels it has seen. A filled shape
//! therefore gives one outer contour, and a ring gives an outer contour with a hole contour as its child.
//! Every non-zero pixel of the input is foreground.

use image::GrayImage;

/// Neighbour directions `(dx, dy)`, clockwise on screen (y grows downwards): E, SE, S, SW, W, NW, N, NE.
const DIRS: [(isize, isize); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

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

/// Length of the run of `value` at the start of `s`, checked a block of 16 at a time so it vectorises.
fn run_of(s: &[i32], value: i32) -> usize {
    let mut at = 0;
    for block in s.as_chunks::<16>().0 {
        if block.iter().fold(0, |any, &c| any | (c ^ value)) != 0 {
            break;
        }
        at += 16;
    }
    at + s[at..].iter().take_while(|&&c| c == value).count()
}

/// Follows the border that starts at `start` (picture position `xy`), marks its pixels in `f` with `nbd` and
/// appends their positions to `path`. `from` is the direction of the background pixel the border was found next
/// to. The position is stepped along with the index, so no division is needed per border pixel.
fn follow(
    f: &mut [i32],
    offsets: &[isize; 8],
    (start, mut xy): (usize, (i32, i32)),
    from: usize,
    nbd: i32,
    path: &mut Vec<(i32, i32)>,
) {
    let at = |i: usize, d: usize| i.wrapping_add_signed(offsets[d]);
    let Some(first) = (0..8)
        .map(|k| (from + k) & 7)
        .find(|&d| f[at(start, d)] != 0)
    else {
        f[start] = -nbd;
        path.push(xy);
        return;
    };
    let second = at(start, first);
    let (mut cur, mut to_prev) = (start, first);
    loop {
        // Look around `cur` counter-clockwise, beginning after the pixel we came from; that pixel is always
        // foreground, so the search ends.
        let mut d = (to_prev + 7) & 7;
        let mut east_is_background = false;
        let next = loop {
            let n = at(cur, d);
            if f[n] != 0 {
                break n;
            }
            east_is_background |= d == 0;
            d = (d + 7) & 7;
        };
        if east_is_background {
            f[cur] = -nbd;
        } else if f[cur] == 1 {
            f[cur] = nbd;
        }
        path.push(xy);
        if next == start && cur == second {
            return;
        }
        xy = (xy.0 + DIRS[d].0 as i32, xy.1 + DIRS[d].1 as i32);
        (cur, to_prev) = (next, (d + 4) & 7);
    }
}

/// Finds the borders of the non-zero pixels of `image`.
///
/// Returns every border for [`Retrieval::Tree`] (outer borders and holes, each with the index of its parent), or
/// just the outermost outer borders for [`Retrieval::External`]. Borders come in the order their first pixel is
/// met in a raster scan. A single isolated pixel is a border of one point.
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix::imgproc::contours::{Retrieval, find_contours};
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
    let mut scan = Scan::new(image, retrieval);
    for y in 1..=scan.h {
        scan.row(y);
    }
    scan.found
}

/// State of the Suzuki-Abe raster scan: the padded label image and the borders met so far.
struct Scan {
    f: Vec<i32>,
    w: usize,
    h: usize,
    stride: usize,
    offsets: [isize; 8],
    retrieval: Retrieval,
    /// `(is_hole, parent)` per border id. Border 1 is the picture frame, a hole with no parent; border ids from
    /// 2 are the contours in order.
    borders: Vec<(bool, usize)>,
    found: Vec<Contour>,
    path: Vec<(i32, i32)>,
}

impl Scan {
    fn new(image: &GrayImage, retrieval: Retrieval) -> Self {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let stride = w + 2;
        let mut f = vec![0i32; stride * (h + 2)];
        if w > 0 {
            for (row, src) in image.as_raw().chunks_exact(w).enumerate() {
                let dst = &mut f[(row + 1) * stride + 1..][..w];
                dst.iter_mut()
                    .zip(src)
                    .for_each(|(d, s)| *d = i32::from(*s != 0));
            }
        }
        Self {
            f,
            w,
            h,
            stride,
            offsets: DIRS.map(|(dx, dy)| dy * stride as isize + dx),
            retrieval,
            borders: vec![(false, 0), (true, 0)],
            found: Vec::new(),
            path: Vec::new(),
        }
    }

    /// Scans row `y` (1-based in the padded image), tracing every border that starts on it.
    fn row(&mut self, y: usize) {
        let row_end = y * self.stride + self.w;
        let mut lnbd = 1usize;
        let mut x = 1;
        while x <= self.w {
            let i = y * self.stride + x;
            let v = self.f[i];
            if v == 0 {
                // Jump over the run of background to the next foreground pixel of the row.
                x += run_of(&self.f[i..=row_end], 0);
                continue;
            }
            if let Some((is_hole, from)) = self.border_start(i, v) {
                if is_hole && v > 1 {
                    lnbd = v as usize;
                }
                self.trace(lnbd, (i, (x as i32 - 1, y as i32 - 1)), is_hole, from);
            }
            x += 1;
            if self.f[i] != 1 {
                lnbd = self.f[i].unsigned_abs() as usize;
            } else {
                // Inside a run of unvisited foreground only the last pixel can start a border (a hole).
                x += run_of(&self.f[i + 1..=row_end], 1).saturating_sub(1);
            }
        }
    }

    /// Whether the foreground pixel `i` (label `v`) starts an outer border or a hole, with the direction the
    /// trace begins from.
    #[inline(always)]
    fn border_start(&self, i: usize, v: i32) -> Option<(bool, usize)> {
        if v == 1 && self.f[i - 1] == 0 {
            Some((false, 4))
        } else if v >= 1 && self.f[i + 1] == 0 {
            Some((true, 0))
        } else {
            None
        }
    }

    /// Follows the new border starting `at`, records its parent from `lnbd`, and keeps it if `retrieval` asks.
    fn trace(&mut self, lnbd: usize, at: (usize, (i32, i32)), is_hole: bool, from: usize) {
        let (lnbd_hole, lnbd_parent) = self.borders[lnbd];
        let parent = if lnbd_hole == is_hole {
            lnbd_parent
        } else {
            lnbd
        };
        self.borders.push((is_hole, parent));
        self.path.clear();
        let nbd = self.borders.len() as i32 - 1;
        follow(&mut self.f, &self.offsets, at, from, nbd, &mut self.path);
        let tree = self.retrieval == Retrieval::Tree;
        if tree || (!is_hole && parent == 1) {
            self.found.push(Contour {
                points: self.path.clone(),
                is_hole,
                parent: (tree && parent > 1).then(|| parent - 2),
            });
        }
    }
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

/// The point of the chain `a..b` (indices modulo the length, `a` and `b` excluded) farthest from the line through
/// `points[a]` and `points[b]`, with its distance. The line's length is divided out once, not per point.
fn farthest(points: &[(i32, i32)], (a, b): (usize, usize)) -> (usize, f64) {
    let n = points.len();
    let (pa, pb) = (points[a], points[b]);
    let (dx, dy) = (i64::from(pb.0 - pa.0), i64::from(pb.1 - pa.1));
    let len = ((dx * dx + dy * dy) as f64).sqrt();
    let scale = if len == 0.0 { 1.0 } else { 1.0 / len };
    let mut best = (a, -1.0);
    let mut i = a + 1;
    while i % n != b {
        let at = i % n;
        let (px, py) = (
            i64::from(points[at].0 - pa.0),
            i64::from(points[at].1 - pa.1),
        );
        let distance = if len == 0.0 {
            ((px * px + py * py) as f64).sqrt()
        } else {
            (dx * py - dy * px).abs() as f64 * scale
        };
        if distance > best.1 {
            best = (at, distance);
        }
        i += 1;
    }
    best
}

/// Marks in `keep` the points of the chain `first..=last` (indices modulo the length) that Ramer-Douglas-Peucker
/// keeps, with an explicit stack instead of recursion.
fn simplify_chain(
    points: &[(i32, i32)],
    keep: &mut [bool],
    (first, last): (usize, usize),
    epsilon: f64,
) {
    let mut stack = vec![(first, last)];
    while let Some((a, b)) = stack.pop() {
        let (at, distance) = farthest(points, (a, b));
        if distance > epsilon {
            keep[at] = true;
            stack.push((a, at));
            stack.push((at, b));
        }
    }
}

/// Simplifies a polygon so that no dropped point is farther than `epsilon` from the result (Douglas-Peucker, as
/// `approxPolyDP`). A `closed` contour is split at the point farthest from its first point.
///
/// ```
/// use oxipix::imgproc::contours::approx_poly_dp;
///
/// let line = [(0, 0), (5, 0), (10, 0), (10, 10)];
/// assert_eq!(approx_poly_dp(&line, 1.0, false), vec![(0, 0), (10, 0), (10, 10)]);
/// ```
#[must_use]
pub fn approx_poly_dp(points: &[(i32, i32)], epsilon: f64, closed: bool) -> Vec<(i32, i32)> {
    let n = points.len();
    if n < 3 {
        return points.to_vec();
    }
    let mut keep = vec![false; n];
    if closed {
        let split = farthest(points, (0, 0)).0;
        keep[0] = true;
        keep[split] = true;
        simplify_chain(points, &mut keep, (0, split), epsilon);
        simplify_chain(points, &mut keep, (split, 0), epsilon);
    } else {
        keep[0] = true;
        keep[n - 1] = true;
        simplify_chain(points, &mut keep, (0, n - 1), epsilon);
    }
    points
        .iter()
        .zip(keep)
        .filter(|(_, k)| *k)
        .map(|(p, _)| *p)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imgproc::testing::noise;
    use image::Luma;
    use imageproc::contours::find_contours as reference;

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
}
