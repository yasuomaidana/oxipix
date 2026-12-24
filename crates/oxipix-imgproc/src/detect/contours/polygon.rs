//! Ramer-Douglas-Peucker simplification (`approxPolyDP`).

use std::cell::RefCell;

thread_local! {
    /// Chain ends still to be visited, kept between calls so that a contour costs one allocation: its result.
    static ENDS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
}

/// Coordinates in `0..SMALL` keep every cross product and squared distance inside `i32`.
const SMALL: u32 = 1 << 14;

/// The largest `key` over `chain` and the index of the first point that has it. Two passes, so that the maximum
/// is a plain reduction that vectorises.
#[inline(always)]
fn first_max<K: Copy + Ord + Default>(
    chain: &[(i32, i32)],
    key: impl Fn((i32, i32)) -> K,
) -> (usize, K) {
    let max = chain.iter().fold(K::default(), |m, &p| m.max(key(p)));
    let at = chain.iter().position(|&p| key(p) == max).unwrap_or(0);
    (at, max)
}

/// The point of `chain` farthest from the line through `pa` and `pb`, with its distance. Distances are compared
/// as integers (`|cross product|`, or the squared distance to `pa` when the line has no length) and only the
/// largest is turned into a length.
fn farthest(chain: &[(i32, i32)], (pa, pb): ((i32, i32), (i32, i32)), small: bool) -> (usize, f64) {
    let (dx, dy) = (pb.0 - pa.0, pb.1 - pa.1);
    if (dx, dy) == (0, 0) {
        let (at, squared) = first_max(chain, |p| {
            let (px, py) = (i64::from(p.0 - pa.0), i64::from(p.1 - pa.1));
            px * px + py * py
        });
        return (at, (squared as f64).sqrt());
    }
    let (at, cross) = if small {
        let (at, cross) = first_max(chain, |p| (dx * (p.1 - pa.1) - dy * (p.0 - pa.0)).abs());
        (at, f64::from(cross))
    } else {
        let (at, cross) = first_max(chain, |p| {
            (i64::from(dx) * i64::from(p.1 - pa.1) - i64::from(dy) * i64::from(p.0 - pa.0)).abs()
        });
        (at, cross as f64)
    };
    let (dx, dy) = (i64::from(dx), i64::from(dy));
    let len = ((dx * dx + dy * dy) as f64).sqrt();
    (at, cross * (1.0 / len))
}

/// One simplification: the contour, the tolerance and the vertices kept so far, in contour order.
struct Simplifier<'a> {
    points: &'a [(i32, i32)],
    epsilon: f64,
    small: bool,
    kept: Vec<(i32, i32)>,
}

impl Simplifier<'_> {
    /// Point `i` of the contour, where the index one past the end closes the contour on its first point.
    fn point(&self, i: usize) -> (i32, i32) {
        self.points[if i == self.points.len() { 0 } else { i }]
    }

    /// The vertex that splits the chain `a..b`: its farthest point, when that is beyond the tolerance.
    fn split(&self, a: usize, b: usize) -> Option<usize> {
        let chain = &self.points[a + 1..b];
        if chain.is_empty() {
            return None;
        }
        let (at, distance) = farthest(chain, (self.points[a], self.point(b)), self.small);
        (distance > self.epsilon).then_some(a + 1 + at)
    }

    /// Appends the vertices kept after `first` up to and including `last`, in order. The explicit stack holds the
    /// ends of the chains still open, the nearest on top.
    fn chain(&mut self, (first, last): (usize, usize), ends: &mut Vec<usize>) {
        ends.clear();
        ends.push(last);
        let mut a = first;
        while let Some(&b) = ends.last() {
            if let Some(at) = self.split(a, b) {
                ends.push(at);
            } else {
                ends.pop();
                self.kept.push(self.point(b));
                a = b;
            }
        }
    }
}

/// Simplifies a polygon so that no dropped point is farther than `epsilon` from the result (Douglas-Peucker, as
/// `approxPolyDP`). A `closed` contour is split at the point farthest from its first point.
///
/// ```
/// use oxipix_imgproc::contours::approx_poly_dp;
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
    // Negative coordinates set the high bits, so they take the wide path too.
    let bits = points.iter().fold(0, |any, &(x, y)| any | x | y);
    let mut simplifier = Simplifier {
        points,
        epsilon,
        small: bits.cast_unsigned() < SMALL,
        kept: Vec::with_capacity(16),
    };
    simplifier.kept.push(points[0]);
    ENDS.with_borrow_mut(|ends| {
        if closed {
            let split = 1 + farthest(&points[1..], (points[0], points[0]), simplifier.small).0;
            simplifier.chain((0, split), ends);
            simplifier.chain((split, n), ends);
            // The second chain ends on the first point again.
            simplifier.kept.pop();
        } else {
            simplifier.chain((0, n - 1), ends);
        }
    });
    simplifier.kept
}
