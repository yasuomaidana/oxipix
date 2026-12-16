//! The kernel over a band of rows.
//!
//! Samples are kept as planar rows, bytes for the differences and `f32` for the sums, in a ring that holds only
//! the rows the window needs. Pixels are worked on [`LANES`] at a time, so the four running sums stay in
//! registers while the taps go by. Only the table read is scalar. For small windows the weight of a pair of
//! pixels is worked out once and used by both of them: the pair has the same distance and the same difference.

use super::{Plan, TABLE, Tap};

/// Pixels handled together.
const LANES: usize = 16;

/// Largest radius whose weights are kept between pixels. Larger windows would hold too many rows of them.
const SHARED_RADIUS: usize = 4;

type Lane = [f32; LANES];

#[inline(always)]
fn lane<T>(row: &[T], at: usize) -> &[T; LANES] {
    row[at..at + LANES].try_into().expect("a whole lane")
}

/// The weights of [`LANES`] pairs of pixels a tap apart: its spatial weight times that of their difference.
#[inline(always)]
fn pair_weights<const C: usize>(
    spatial: f32,
    colour: &[f32; TABLE],
    a: [&[u8; LANES]; C],
    b: [&[u8; LANES]; C],
) -> Lane {
    let mut difference = [0u16; LANES];
    for c in 0..C {
        for i in 0..LANES {
            difference[i] += u16::from(a[c][i].abs_diff(b[c][i]));
        }
    }
    std::array::from_fn(|i| spatial * colour[usize::from(difference[i]) % TABLE])
}

/// Where a tap takes its weights from. A type for each source, so that each gets a loop of its own.
trait Weights<const C: usize>: Copy {
    /// The weights of the [`LANES`] pixels from column `x` on.
    fn lane(&self, centre: [&[u8]; C], x: usize) -> Lane;
}

/// Already worked out, one for each pixel of the row.
#[derive(Clone, Copy)]
struct Stored<'a>(&'a [f32]);

impl<const C: usize> Weights<C> for Stored<'_> {
    #[inline(always)]
    fn lane(&self, _: [&[u8]; C], x: usize) -> Lane {
        *lane(self.0, x)
    }
}

/// Worked out from the tap, the colour table and the bytes of the neighbours.
#[derive(Clone, Copy)]
struct Computed<'a, const C: usize> {
    spatial: f32,
    colour: &'a [f32; TABLE],
    neighbours: [&'a [u8]; C],
}

impl<const C: usize> Weights<C> for Computed<'_, C> {
    #[inline(always)]
    fn lane(&self, centre: [&[u8]; C], x: usize) -> Lane {
        pair_weights::<C>(
            self.spatial,
            self.colour,
            std::array::from_fn(|c| lane(centre[c], x)),
            std::array::from_fn(|c| lane(self.neighbours[c], x)),
        )
    }
}

/// One tap of one output row: its weights and the neighbours, each starting at the first pixel.
struct Neighbours<'a, W, const C: usize> {
    weights: W,
    samples: [&'a [f32]; C],
}

/// The sums of [`LANES`] pixels over all taps, in the order of the taps.
#[inline(always)]
fn gather<W: Weights<C>, const C: usize>(
    taps: &[Neighbours<'_, W, C>],
    centre: [&[u8]; C],
    x: usize,
) -> ([Lane; C], Lane) {
    let (mut sum, mut total) = ([[0.0f32; LANES]; C], [0.0f32; LANES]);
    for tap in taps {
        let samples: [&Lane; C] = std::array::from_fn(|c| lane(tap.samples[c], x));
        let weights = tap.weights.lane(centre, x);
        for i in 0..LANES {
            total[i] += weights[i];
        }
        for c in 0..C {
            for i in 0..LANES {
                sum[c][i] += weights[i] * samples[c][i];
            }
        }
    }
    (sum, total)
}

/// Writes the weighted mean of each pixel of a row.
fn means<W: Weights<C>, const C: usize>(
    taps: &[Neighbours<'_, W, C>],
    centre: [&[u8]; C],
    out: &mut [u8],
) {
    for (i, pixels) in out.chunks_mut(LANES * C).enumerate() {
        let (sum, total) = gather(taps, centre, i * LANES);
        let mean: [[u8; LANES]; C] =
            std::array::from_fn(|c| std::array::from_fn(|i| (sum[c][i] / total[i] + 0.5) as u8));
        for (x, pixel) in pixels.as_chunks_mut::<C>().0.iter_mut().enumerate() {
            *pixel = std::array::from_fn(|c| mean[c][x]);
        }
    }
}

/// Rows of the picture as padded planes; row `y` of the padded picture lives in slot `y % rows`.
struct Planes<T, const C: usize> {
    data: Vec<T>,
    rows: usize,
    stride: usize,
}

impl<T: Copy + Default, const C: usize> Planes<T, C> {
    fn new(rows: usize, stride: usize) -> Self {
        Self {
            data: vec![T::default(); rows * stride * C],
            rows,
            stride,
        }
    }

    /// Padded row `y` of channel `c`.
    #[inline(always)]
    fn plane(&mut self, y: usize, c: usize) -> &mut [T] {
        let at = (c * self.rows + y % self.rows) * self.stride;
        &mut self.data[at..][..self.stride]
    }

    /// Padded row `y` from column `x` on, one slice for each channel.
    #[inline(always)]
    fn row(&self, y: usize, x: usize) -> [&[T]; C] {
        std::array::from_fn(|c| {
            let at = (c * self.rows + y % self.rows) * self.stride;
            &self.data[at..][..self.stride][x..]
        })
    }
}

/// The rows of the window, as the bytes of the picture and again as the numbers that are summed.
struct Ring<const C: usize> {
    bytes: Planes<u8, C>,
    values: Planes<f32, C>,
}

impl<const C: usize> Ring<C> {
    fn new(rows: usize, stride: usize) -> Self {
        Self {
            bytes: Planes::new(rows, stride),
            values: Planes::new(rows, stride),
        }
    }

    /// Stores `source` (interleaved) as padded row `y`, repeating its edge pixels `radius` times and more.
    fn load(&mut self, y: usize, source: &[u8], radius: usize) {
        let pixels = source.as_chunks::<C>().0;
        let (lanes, rest) = pixels.as_chunks::<LANES>();
        for c in 0..C {
            let plane = self.bytes.plane(y, c);
            let (left, inside) = plane.split_at_mut(radius);
            let (inside, right) = inside.split_at_mut(pixels.len());
            left.fill(source[c]);
            let (out, tail) = inside.as_chunks_mut::<LANES>();
            for (out, lane) in out.iter_mut().zip(lanes) {
                *out = std::array::from_fn(|i| lane[i][c]);
            }
            for (out, pixel) in tail.iter_mut().zip(rest) {
                *out = pixel[c];
            }
            right.fill(source[source.len() - C + c]);
            for (value, byte) in self.values.plane(y, c).iter_mut().zip(plane) {
                *value = f32::from(*byte);
            }
        }
    }
}

/// The weights between each pixel and the one a tap ahead of it, for the last `dy + 1` rows.
struct Shared {
    data: Vec<f32>,
    rows: usize,
    len: usize,
    /// Columns left of the picture that the opposite tap reads.
    before: usize,
}

impl Shared {
    fn new(tap: &Tap, width: usize) -> Self {
        let rows = tap.dy.unsigned_abs() + 1;
        // A lane more than the picture: the taps start up to `dx` columns in.
        let len = width.next_multiple_of(LANES) + LANES;
        Self {
            data: vec![0.0; rows * len],
            rows,
            len,
            before: tap.dx.max(0) as usize,
        }
    }

    fn row(&self, y: usize) -> &[f32] {
        &self.data[(y % self.rows) * self.len..][..self.len]
    }

    /// Works out the weights of padded row `y`.
    fn fill<const C: usize>(
        &mut self,
        y: usize,
        tap: &Tap,
        colour: &[f32; TABLE],
        ring: &Ring<C>,
        radius: usize,
    ) {
        let from = radius - self.before;
        let here = ring.bytes.row(y, from);
        let there = ring.bytes.row(
            y.wrapping_add_signed(tap.dy),
            from.wrapping_add_signed(tap.dx),
        );
        let row = &mut self.data[(y % self.rows) * self.len..][..self.len];
        for (i, out) in row.as_chunks_mut::<LANES>().0.iter_mut().enumerate() {
            let x = i * LANES;
            *out = pair_weights::<C>(
                tap.weight,
                colour,
                std::array::from_fn(|c| lane(here[c], x)),
                std::array::from_fn(|c| lane(there[c], x)),
            );
        }
    }
}

/// Is this the tap of a pair that works the weights out: the one below, or to the right on the same row.
fn leads(tap: &Tap) -> bool {
    tap.dy > 0 || (tap.dy == 0 && tap.dx > 0)
}

/// The rows of one band and everything they need.
struct Band<'a, const C: usize> {
    plan: &'a Plan,
    ring: Ring<C>,
    /// One entry for each leading tap, in the order of the taps; empty for large windows.
    shared: Vec<Shared>,
    ones: Vec<f32>,
}

impl<'a, const C: usize> Band<'a, C> {
    fn new(plan: &'a Plan, width: usize) -> Self {
        let radius = plan.radius;
        let padded = width.next_multiple_of(LANES);
        let shared = plan
            .taps
            .iter()
            .filter(|tap| radius <= SHARED_RADIUS && leads(tap))
            .map(|tap| Shared::new(tap, width))
            .collect();
        Self {
            plan,
            // Room for a whole last lane plus the columns a tap reaches over.
            ring: Ring::new(2 * radius + 1, padded + 2 * radius + LANES),
            shared,
            ones: vec![1.0; padded],
        }
    }

    /// Works out the shared weights of padded row `y`, for the taps that still need that row.
    fn weigh(&mut self, y: usize, first: usize) {
        let taps = self.plan.taps.iter().filter(|tap| leads(tap));
        for (shared, tap) in self.shared.iter_mut().zip(taps) {
            if y + tap.dy.unsigned_abs() >= first {
                shared.fill(y, tap, &self.plan.colour, &self.ring, self.plan.radius);
            }
        }
    }

    /// The taps of padded row `y`, with the weights that `source` gives for a tap and its neighbour's place.
    fn neighbours<W>(
        &self,
        y: usize,
        mut source: impl FnMut(&Tap, usize, usize) -> W,
    ) -> Vec<Neighbours<'_, W, C>> {
        self.plan
            .taps
            .iter()
            .map(|tap| {
                let ny = y.wrapping_add_signed(tap.dy);
                let nx = self.plan.radius.wrapping_add_signed(tap.dx);
                Neighbours {
                    weights: source(tap, ny, nx),
                    samples: self.ring.values.row(ny, nx),
                }
            })
            .collect()
    }

    /// Filters padded row `y` into `out`.
    fn filter(&self, y: usize, out: &mut [u8]) {
        let centre = self.ring.bytes.row(y, self.plan.radius);
        if self.shared.is_empty() {
            let taps = self.neighbours(y, |tap, ny, nx| Computed {
                spatial: tap.weight,
                colour: &self.plan.colour,
                neighbours: self.ring.bytes.row(ny, nx),
            });
            means(&taps, centre, out);
        } else {
            // Trailing taps come in the reverse order of the leading ones.
            let (mut leading, mut trailing) = (0, self.shared.len());
            let taps = self.neighbours(y, |tap, ny, _| {
                if (tap.dx, tap.dy) == (0, 0) {
                    Stored(&self.ones)
                } else if leads(tap) {
                    let shared = &self.shared[leading];
                    leading += 1;
                    Stored(&shared.row(y)[shared.before..])
                } else {
                    trailing -= 1;
                    let shared = &self.shared[trailing];
                    Stored(&shared.row(ny)[shared.before.wrapping_add_signed(tap.dx)..])
                }
            });
            means(&taps, centre, out);
        }
    }
}

/// Filters the rows of `out`, which start at row `first` of the `width` wide picture `image`.
pub(super) fn filter_band<const C: usize>(
    image: &[u8],
    width: usize,
    plan: &Plan,
    first: usize,
    out: &mut [u8],
) {
    let row_len = width * C;
    let (radius, height) = (plan.radius, image.len() / row_len);
    let mut band = Band::<C>::new(plan, width);
    // Row `y` of the padded picture is row `y - radius` of the picture, clamped to it.
    let load = |ring: &mut Ring<C>, y: usize| {
        let source = y.saturating_sub(radius).min(height - 1);
        ring.load(y, &image[source * row_len..][..row_len], radius);
    };
    let first = first + radius;
    let above = first - radius;
    for y in above..first + radius {
        load(&mut band.ring, y);
    }
    // The opposite taps of the first rows read weights of the rows above the band.
    for y in above..first {
        band.weigh(y, first);
    }
    for (i, out) in out.chunks_exact_mut(row_len).enumerate() {
        let y = first + i;
        load(&mut band.ring, y + radius);
        band.weigh(y, first);
        band.filter(y, out);
    }
}
