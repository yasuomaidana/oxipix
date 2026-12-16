//! The candidate map of a run of rows: derivatives, magnitudes and non-maximum suppression.
//!
//! Only three rows of derivatives and magnitudes are alive at a time, so a band needs no whole plane. The loops
//! are branch-free over equally long slices, which the compiler vectorises.

use super::{STRONG, WEAK};

/// `tan(22.5 deg)` and `tan(67.5 deg)` times 2^15.
const TAN_22_5: u32 = 13_573;
const TAN_67_5: u32 = 79_109;

/// Writes the x and y derivatives of one row; the third slice is scratch of `2 * (width + 2)` elements.
pub(super) trait Derivatives: Fn(usize, &mut [i16], &mut [i16], &mut [i16]) + Sync {}
impl<F: Fn(usize, &mut [i16], &mut [i16], &mut [i16]) + Sync> Derivatives for F {}

/// The 3x3 Sobel derivatives of row `y` of a `width` x `height` picture, edge pixels repeated.
///
/// The columns are combined first (`[1 2 1]` and `[-1 0 1]` over the three rows), then along the row.
pub(super) fn sobel_row(
    pixels: &[u8],
    (width, height): (usize, usize),
    y: usize,
    (gx, gy): (&mut [i16], &mut [i16]),
    scratch: &mut [i16],
) {
    let row = |y: usize| &pixels[y * width..][..width];
    let (above, here, below) = (
        row(y.saturating_sub(1)),
        row(y),
        row((y + 1).min(height - 1)),
    );
    let (sum, diff) = scratch.split_at_mut(width + 2);
    let columns = above.iter().zip(here).zip(below);
    for (((a, m), b), (s, d)) in columns.zip(sum[1..].iter_mut().zip(&mut diff[1..])) {
        let (a, m, b) = (i16::from(*a), i16::from(*m), i16::from(*b));
        (*s, *d) = (a + 2 * m + b, b - a);
    }
    for line in [&mut *sum, &mut *diff] {
        (line[0], line[width + 1]) = (line[1], line[width]);
    }
    for (x, out) in gx.iter_mut().enumerate() {
        *out = sum[x + 2] - sum[x];
    }
    for (x, out) in gy.iter_mut().enumerate() {
        *out = diff[x] + 2 * diff[x + 1] + diff[x + 2];
    }
}

/// `sqrt(gx^2 + gy^2)` of every pixel of a row.
fn magnitude(gx: &[i16], gy: &[i16], out: &mut [f32]) {
    for ((m, a), b) in out.iter_mut().zip(gx).zip(gy) {
        let (a, b) = (f32::from(*a), f32::from(*b));
        *m = (a * a + b * b).sqrt();
    }
}

/// Pixels suppressed together, a whole number of vectors.
const GROUP: usize = 16;

/// The candidate state of the middle pixel of a 3x3 window of magnitudes (rows top to bottom) with the gradient
/// `(dx, dy)`. Every choice is a select, so that a group of pixels compiles to vector code.
#[inline(always)]
fn candidate(m: [f32; 9], (dx, dy): (i16, i16), (low, high): (f32, f32)) -> u8 {
    let (ax, steep) = (
        u32::from(dx.unsigned_abs()),
        u32::from(dy.unsigned_abs()) << 15,
    );
    let (flat, tall) = (steep < ax * TAN_22_5, steep > ax * TAN_67_5);
    // Both negative or both not: the gradient runs from the upper left to the lower right.
    let falling = (dx < 0) == (dy < 0);
    let diagonal = |a: f32, b: f32| if falling { a } else { b };
    let choose = |across: f32, down: f32, slanted: f32| {
        if flat {
            across
        } else if tall {
            down
        } else {
            slanted
        }
    };
    let before = choose(m[3], m[1], diagonal(m[0], m[2]));
    let after = choose(m[5], m[7], diagonal(m[8], m[6]));
    let keep = (m[4] >= low) & (m[4] >= before) & (m[4] > after);
    u8::from(keep) * if m[4] >= high { STRONG } else { WEAK }
}

/// The `N` values of `row` from `at` on.
#[inline(always)]
fn take<T: Copy, const N: usize>(row: &[T], at: usize) -> [T; N] {
    *row[at..].first_chunk().expect("the row is long enough")
}

/// [`candidate`] for the `N` pixels from column `at + 1` on.
#[inline(always)]
fn group<const N: usize>(
    mag: [&[f32]; 3],
    (gx, gy): (&[i16], &[i16]),
    thresholds: (f32, f32),
    at: usize,
) -> [u8; N] {
    let middle: [f32; N] = take(mag[1], at + 1);
    // Flat areas are common and need no more than this.
    if !middle
        .iter()
        .fold(false, |any, &m| any | (m >= thresholds.0))
    {
        return [0; N];
    }
    // Named one by one: nested arrays do not compile to vector code.
    let [a, b, c]: [[f32; N]; 3] = [take(mag[0], at), take(mag[0], at + 1), take(mag[0], at + 2)];
    let [d, f]: [[f32; N]; 2] = [take(mag[1], at), take(mag[1], at + 2)];
    let [g, h, k]: [[f32; N]; 3] = [take(mag[2], at), take(mag[2], at + 1), take(mag[2], at + 2)];
    let (gx, gy): ([i16; N], [i16; N]) = (take(gx, at + 1), take(gy, at + 1));
    let mut out = [0; N];
    for i in 0..N {
        let window = [a[i], b[i], c[i], d[i], middle[i], f[i], g[i], h[i], k[i]];
        out[i] = candidate(window, (gx[i], gy[i]), thresholds);
    }
    out
}

/// The candidates of one row: a pixel that is the strongest along its gradient becomes [`WEAK`] from `low` and
/// [`STRONG`] from `high`. The first and the last pixel never do. `mag` holds the row above, the row and the row
/// below; rows are at least three pixels long.
pub(super) fn suppress_row(
    mag: [&[f32]; 3],
    derivatives: (&[i16], &[i16]),
    thresholds: (f32, f32),
    out: &mut [u8],
) {
    let inner = out.len() - 2;
    out[0] = 0;
    out[inner + 1] = 0;
    if inner < GROUP {
        for at in 0..inner {
            out[at + 1..=at + 1].copy_from_slice(&group::<1>(mag, derivatives, thresholds, at));
        }
        return;
    }
    // The last group overlaps the one before it, which writes the same values twice.
    let starts = (0..inner - GROUP).step_by(GROUP).chain([inner - GROUP]);
    for at in starts {
        out[at + 1..][..GROUP].copy_from_slice(&group::<GROUP>(mag, derivatives, thresholds, at));
    }
}

/// The last three rows of derivatives and magnitudes of a band.
struct Ring {
    width: usize,
    gx: Vec<i16>,
    gy: Vec<i16>,
    mag: Vec<f32>,
    scratch: Vec<i16>,
    /// The first row not computed yet.
    next: usize,
}

impl Ring {
    fn new(width: usize, first: usize) -> Self {
        Self {
            width,
            gx: vec![0; 3 * width],
            gy: vec![0; 3 * width],
            mag: vec![0.0; 3 * width],
            scratch: vec![0; 2 * (width + 2)],
            next: first,
        }
    }

    /// The place of row `y` in the ring.
    fn slot(&self, y: usize) -> std::ops::Range<usize> {
        let start = y % 3 * self.width;
        start..start + self.width
    }

    /// Computes every row up to `last`.
    fn advance(&mut self, last: usize, source: &impl Derivatives) {
        while self.next <= last {
            let at = self.slot(self.next);
            let (gx, gy) = (&mut self.gx[at.clone()], &mut self.gy[at.clone()]);
            source(self.next, gx, gy, &mut self.scratch);
            magnitude(gx, gy, &mut self.mag[at]);
            self.next += 1;
        }
    }
}

/// Produces the candidate rows of a band, one after the other.
pub(super) struct Candidates<'a, S> {
    ring: Ring,
    source: &'a S,
    height: usize,
    thresholds: (f32, f32),
}

impl<'a, S: Derivatives> Candidates<'a, S> {
    /// For rows from `first` on, of a `width` x `height` picture that is at least 3 x 3.
    pub(super) fn new(
        source: &'a S,
        (width, height): (usize, usize),
        thresholds: (f32, f32),
        first: usize,
    ) -> Self {
        Self {
            ring: Ring::new(width, first.saturating_sub(1)),
            source,
            height,
            thresholds,
        }
    }

    /// Writes the candidates of row `y`; rows must be asked for in order.
    pub(super) fn row(&mut self, y: usize, out: &mut [u8]) {
        if y == 0 || y + 1 >= self.height {
            out.fill(0);
            return;
        }
        self.ring.advance(y + 1, self.source);
        let ring = &self.ring;
        let mag = [y - 1, y, y + 1].map(|row| &ring.mag[ring.slot(row)]);
        let derivatives = (&ring.gx[ring.slot(y)], &ring.gy[ring.slot(y)]);
        suppress_row(mag, derivatives, self.thresholds, out);
    }
}
