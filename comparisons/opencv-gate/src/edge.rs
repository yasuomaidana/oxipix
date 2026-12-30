//! The band of a warped picture that shows the outermost pixel of the source. OpenCV fades that pixel into the border
//! and oxipix cuts it off, so only there may the two differ in opacity.

/// Positions are off by up to 1/32 pixel in OpenCV's fixed-point tables.
const SLACK: f64 = 1.0 / 16.0;

type Point = (f64, f64);

/// Whether `v` is less than a pixel from the outermost pixel centres of `n` samples, on the outside, and whether it
/// is inside of them.
fn place(v: f64, n: u32) -> (bool, bool) {
    let last = f64::from(n) - 1.0;
    let near = v > -1.0 - SLACK && v < last + 1.0 + SLACK;
    (near, v > SLACK && v < last - SLACK)
}

/// For every pixel of a `w` x `h` output whether `source`, its position in a source of the same size, is in the band.
pub fn band((w, h): (u32, u32), source: impl Fn(Point) -> Point) -> Vec<bool> {
    (0..h)
        .flat_map(|y| (0..w).map(move |x| (f64::from(x), f64::from(y))))
        .map(|at| {
            let (u, v) = source(at);
            let ((near_u, in_u), (near_v, in_v)) = (place(u, w), place(v, h));
            near_u && near_v && !(in_u && in_v)
        })
        .collect()
}

/// The projective map that takes the corners of the rectangle from the origin to `(right, bottom)`, clockwise from the
/// origin, to `quad` (Heckbert's closed form).
pub fn onto(quad: [Point; 4], (right, bottom): Point) -> impl Fn(Point) -> Point {
    let [p0, p1, p2, p3] = quad;
    let less = |a: Point, b: Point| (a.0 - b.0, a.1 - b.1);
    let cross = |a: Point, b: Point| a.0 * b.1 - a.1 * b.0;
    let (e1, e2) = (less(p1, p2), less(p3, p2));
    let rest = (p0.0 - p1.0 + p2.0 - p3.0, p0.1 - p1.1 + p2.1 - p3.1);
    let g = cross(rest, e2) / cross(e1, e2);
    let k = cross(e1, rest) / cross(e1, e2);
    move |(x, y)| {
        let (s, t) = (x / right, y / bottom);
        let w = 1.0 + g * s + k * t;
        let along = |o: f64, a: f64, b: f64| (o + (a - o + g * a) * s + (b - o + k * b) * t) / w;
        (along(p0.0, p1.0, p3.0), along(p0.1, p1.1, p3.1))
    }
}
