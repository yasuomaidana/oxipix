//! Simplification of closed contours with the results of OpenCV's `approxPolyDP(contour, epsilon, closed = true)`.
//!
//! Three rules set it apart from the textbook Ramer-Douglas-Peucker algorithm:
//!
//! 1. A closed contour has no end points to start from. The search hops to the farthest point three times, and the last
//!    hop is the first chord.
//! 2. The distance of a point is the one to the chord as a segment: beyond an end of the chord, it is the distance to
//!    that end.
//! 3. A last walk around the polygon drops vertices that lie almost on the line between their neighbours.

use std::ops::{Add, Mul, Sub};

type Point = (i32, i32);

/// Coordinates in `0..SMALL` keep every product of two differences, and the sum of two such products, inside `i32`.
const SMALL: u32 = 1 << 14;

/// Hops to the farthest point before the first chord is fixed.
const HOPS: usize = 3;

/// The arithmetic of distances: integers for the coordinates of pictures, `f64` for all others.
trait Number:
    Copy + PartialOrd + From<i32> + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self>
{
}
impl<T: Copy + PartialOrd + From<i32> + Add<Output = T> + Sub<Output = T> + Mul<Output = T>> Number
    for T
{
}

/// `to - from`.
#[inline(always)]
fn step<T: Number>(from: Point, to: Point) -> (T, T) {
    (T::from(to.0) - from.0.into(), T::from(to.1) - from.1.into())
}

#[inline(always)]
fn dot<T: Number>(a: (T, T), b: (T, T)) -> T {
    a.0 * b.0 + a.1 * b.1
}

#[inline(always)]
fn cross<T: Number>(a: (T, T), b: (T, T)) -> T {
    a.0 * b.1 - a.1 * b.0
}

/// Squared length of the step between two points.
#[inline(always)]
fn squared<T: Number>(from: Point, to: Point) -> T {
    let d = step::<T>(from, to);
    dot(d, d)
}

/// The largest `key` over `chain` and the first index that has it; index 0 and zero when no key is above zero.
#[inline(always)]
fn first_max<T: Number>(chain: &[Point], key: impl Fn(Point) -> T) -> (usize, T) {
    let start = (0, T::from(0));
    chain.iter().enumerate().fold(start, |best, (i, &p)| {
        let value = key(p);
        if value > best.1 { (i, value) } else { best }
    })
}

/// The point of the ring farthest from the one at `from`, the first one on the way round, with its squared distance.
fn hop<T: Number>(ring: &[Point], from: usize) -> (usize, T) {
    let key = |p| squared::<T>(ring[from], p);
    let (ahead, far) = first_max(&ring[from + 1..], key);
    let (behind, farther) = first_max(&ring[..from], key);
    if farther > far {
        (behind, farther)
    } else if far > T::from(0) {
        (from + 1 + ahead, far)
    } else {
        (from, far)
    }
}

/// The two ends of the first chord, or `Err` with the only vertex when no point is farther from it than the tolerance.
fn first_chord<T: Number + Into<f64>>(
    ring: &[Point],
    tolerance: f64,
) -> Result<(usize, usize), usize> {
    let (mut from, mut to, mut far) = (0, 0, T::from(0));
    for _ in 0..HOPS {
        from = to;
        (to, far) = hop::<T>(ring, from);
    }
    if far.into() <= tolerance {
        Err(from)
    } else {
        Ok((from, to))
    }
}

/// The farthest point of `chain` from the segment `a` to `b`. Distances are squared and multiplied by the squared
/// length of the segment, which all points share, so nothing is divided.
fn farthest<T: Number>(chain: &[Point], (a, b): (Point, Point)) -> (usize, T) {
    let chord = step::<T>(a, b);
    let length = dot(chord, chord);
    first_max(chain, |p| {
        let from_a = step::<T>(a, p);
        let along = dot(from_a, chord);
        if along < T::from(0) {
            dot(from_a, from_a) * length
        } else if along > length {
            squared::<T>(b, p) * length
        } else {
            let off = cross(chord, from_a);
            off * off
        }
    })
}

/// [`farthest`] for coordinates below [`SMALL`]. No point lies beyond the ends of most chords, and then comparing the
/// cross products is enough: that pass is a plain reduction that vectorises.
fn farthest_small(chain: &[Point], (a, b): (Point, Point)) -> (usize, f64) {
    let chord = step::<i32>(a, b);
    let off = |p| cross(chord, step(a, p)).abs();
    let (most, low, high) = chain.iter().fold((0, 0, 0), |(most, low, high), &p| {
        let along = dot(step::<i32>(a, p), chord);
        (most.max(off(p)), low.min(along), high.max(along))
    });
    if low < 0 || high > dot(chord, chord) {
        let (at, far) = farthest::<i64>(chain, (a, b));
        return (at, far as f64);
    }
    let at = chain.iter().position(|&p| off(p) == most).unwrap_or(0);
    (at, f64::from(most) * f64::from(most))
}

/// The buffers of a simplification, for use on one contour after the other.
#[derive(Default)]
pub(crate) struct Simplifier {
    /// The contour from the first end of the first chord all the way round to the same point again.
    ring: Vec<Point>,
    /// Ends of the chains that are still open, the nearest on top.
    ends: Vec<usize>,
    kept: Vec<Point>,
}

impl Simplifier {
    /// The polygon of the closed contour `points`, see [`approx_closed_polygon`].
    pub(crate) fn simplify(&mut self, points: &[Point], epsilon: f64) -> &[Point] {
        self.kept.clear();
        if points.is_empty() {
            return &self.kept;
        }
        // Negative coordinates set the high bits, so they count as large.
        let bits = points.iter().fold(0, |any, &(x, y)| any | x | y);
        let small = bits.cast_unsigned() < SMALL;
        let tolerance = epsilon.max(0.0).powi(2);
        let chord = if small {
            first_chord::<i32>(points, tolerance)
        } else {
            first_chord::<f64>(points, tolerance)
        };
        match chord {
            Err(only) => self.kept.push(points[only]),
            Ok((from, to)) => {
                self.turn(points, from);
                let half = (to + points.len() - from) % points.len();
                if small {
                    self.split(half, tolerance, farthest_small);
                } else {
                    self.split(half, tolerance, farthest::<f64>);
                }
                self.straighten(tolerance);
            }
        }
        &self.kept
    }

    fn turn(&mut self, points: &[Point], from: usize) {
        self.ring.clear();
        self.ring.extend_from_slice(&points[from..]);
        self.ring.extend_from_slice(&points[..=from]);
    }

    /// Keeps the first point of every chain that needs no further vertex. The chains start as the two halves of the
    /// ring and are cut at their farthest point.
    fn split(
        &mut self,
        half: usize,
        tolerance: f64,
        farthest: impl Fn(&[Point], (Point, Point)) -> (usize, f64),
    ) {
        let ring = &self.ring;
        self.ends.clear();
        self.ends.extend([ring.len() - 1, half]);
        let mut from = 0;
        while let Some(&to) = self.ends.last() {
            let (a, b) = (ring[from], ring[to]);
            let (at, far) = farthest(&ring[from + 1..to], (a, b));
            if far <= tolerance * squared::<f64>(a, b) {
                self.kept.push(a);
                self.ends.pop();
                from = to;
            } else {
                self.ends.push(from + 1 + at);
            }
        }
    }

    /// Walks around the polygon once and drops each vertex that is almost on the line from the vertex kept before it
    /// to the one after it, which is then kept unseen. Stops at two vertices. Lines along an axis keep theirs.
    fn straighten(&mut self, tolerance: f64) {
        let polygon = &mut self.kept;
        let count = polygon.len();
        let (mut left, mut read, mut write) = (count, 0, 0);
        let mut before = polygon[count - 1];
        while read < count && left > 2 {
            // For the last vertex this is the first one already written.
            let after = polygon[(read + 1) % count];
            if on_the_way(before, polygon[read], after, tolerance) {
                before = after;
                left -= 1;
                read += 2;
            } else {
                before = polygon[read];
                read += 1;
            }
            polygon[write] = before;
            write += 1;
        }
        polygon.truncate(left);
    }
}

/// Whether `vertex` is within `1 / sqrt(2)` of the tolerance of the slanted line from `before` to `after`, and the way
/// does not turn back there.
fn on_the_way(before: Point, vertex: Point, after: Point, tolerance: f64) -> bool {
    let line = step::<f64>(before, after);
    let (first, second) = (step::<f64>(before, vertex), step::<f64>(vertex, after));
    line.0 != 0.0
        && line.1 != 0.0
        && dot(first, second) >= 0.0
        && cross(line, first).powi(2) <= 0.5 * tolerance * dot(line, line)
}

/// Simplifies a closed contour to a polygon that no dropped point is much farther from than `epsilon`: point for point
/// the result of OpenCV's `approxPolyDP(contour, epsilon, true)`, with the same first vertex and direction. This is
/// tested for coordinates from 0 to 32767. With larger ones some polygons differ.
///
/// A negative `epsilon` and NaN count as 0, which drops only points on straight lines; OpenCV raises an error for them.
/// A contour that fits within `epsilon` becomes a single point.
///
/// The time grows with the length of the contour times the number of vertices, as in OpenCV: a border of millions of
/// points with a small `epsilon` takes seconds or more.
///
/// ```
/// use oxipix_vectorize::approx_closed_polygon;
///
/// let square = [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0)];
/// assert_eq!(approx_closed_polygon(&square, 0.5), [(0, 0), (0, 2), (2, 2), (2, 0)]);
/// ```
#[must_use]
pub fn approx_closed_polygon(points: &[(i32, i32)], epsilon: f64) -> Vec<(i32, i32)> {
    let mut simplifier = Simplifier::default();
    simplifier.simplify(points, epsilon);
    simplifier.kept
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    /// A long box with a slit, whose outline runs back beyond the ends of some chords.
    const SLIT: [Point; 9] = [
        (0, 0),
        (0, 9),
        (40, 9),
        (40, 5),
        (4, 4),
        (44, 3),
        (38, 2),
        (39, 1),
        (20, 0),
    ];

    /// The integer path and the `f64` path agree: moving the contour away from the small coordinates moves its polygon.
    #[rstest]
    #[case(0.0)]
    #[case(1.0)]
    #[case(3.0)]
    #[case(12.0)]
    fn large_coordinates_give_the_same_polygon(#[case] epsilon: f64) {
        for by in [-50, 20_000] {
            let moved = |chain: &[Point]| -> Vec<Point> {
                chain.iter().map(|p| (p.0 + by, p.1 + by)).collect()
            };
            let polygon = approx_closed_polygon(&SLIT, epsilon);
            assert!(polygon.len() >= 2);
            assert_eq!(
                approx_closed_polygon(&moved(&SLIT), epsilon),
                moved(&polygon)
            );
        }
    }

    #[rstest]
    #[case::nothing(&[], 1.0, &[])]
    #[case::one_point(&[(3, 4)], 1.0, &[(3, 4)])]
    #[case::within_the_tolerance(&[(3, 4), (4, 4), (4, 5)], 2.0, &[(3, 4)])]
    #[case::a_negative_tolerance_is_zero(&[(0, 0), (1, 0), (2, 0), (2, 2)], -5.0, &[(0, 0), (2, 0), (2, 2)])]
    #[case::the_last_walk_drops_a_vertex(&[(5, 20), (0, 1), (19, 10), (17, 14)], 3.0, &[(5, 20), (0, 1), (19, 10)])]
    fn small_chains(#[case] chain: &[Point], #[case] epsilon: f64, #[case] want: &[Point]) {
        assert_eq!(approx_closed_polygon(chain, epsilon), want);
    }
}
