//! Exact Euclidean distance transform in two passes, both of them split into bands of rows.
//!
//! The first pass finds, for every pixel, the distance to the nearest zero of its own column. It is a sweep down
//! and a sweep up over whole rows, so it vectorises. Blocks of [`BLOCK`] rows are swept on their own; what a
//! block cannot see is carried over from its neighbours' edge rows. The second pass takes the lower envelope of
//! the parabolas `(x - v)^2 + g[v]^2` along each row (Felzenszwalb and Huttenlocher, with the integer
//! comparisons of Meijster), separately for every run of non-zero pixels: a parabola behind the zero that ends
//! a run cannot beat that zero.

use image::GrayImage;

use crate::rows::for_each_band_from;

/// Column distance of a column without a zero.
const FAR: f32 = 1e20;

/// Rows of one block of the column pass.
const BLOCK: usize = 16;

/// Elements below which the transform stays on the calling thread.
const MIN_PARALLEL: usize = 1 << 14;

/// One parabola of the lower envelope: its apex column `v`, the squared column distance there and the first
/// column where it is the lowest one.
struct Parabola {
    v: i64,
    squared: i64,
    from: i64,
}

impl Parabola {
    fn at(&self, x: i64) -> i64 {
        (x - self.v) * (x - self.v) + self.squared
    }
}

/// Distances within each block of rows alone: a sweep down and a sweep up.
fn sweep_block(mask: &[u8], out: &mut [f32], w: usize) {
    for (d, m) in out[..w].iter_mut().zip(&mask[..w]) {
        *d = if *m == 0 { 0.0 } else { FAR };
    }
    for y in 1..out.len() / w {
        let (above, row) = out[(y - 1) * w..(y + 1) * w].split_at_mut(w);
        for ((d, a), m) in row.iter_mut().zip(above).zip(&mask[y * w..]) {
            *d = if *m == 0 { 0.0 } else { *a + 1.0 };
        }
    }
    for y in (1..out.len() / w).rev() {
        let (row, below) = out[(y - 1) * w..(y + 1) * w].split_at_mut(w);
        for (d, b) in row.iter_mut().zip(below) {
            *d = d.min(*b + 1.0);
        }
    }
}

/// What reaches each block from the rest of its columns: the distance at the row just above it and at the row
/// just below it, `w` values per block.
struct Carries {
    above: Vec<f32>,
    below: Vec<f32>,
}

/// The carries of the block-local distances `local`.
fn carries(local: &[f32], w: usize) -> Carries {
    let h = local.len() / w;
    let blocks = h.div_ceil(BLOCK);
    let rows = |b: usize| (b * BLOCK, ((b + 1) * BLOCK).min(h));
    let mut above = vec![FAR; blocks * w];
    let mut below = vec![FAR; blocks * w];
    for b in 1..blocks {
        let (first, end) = rows(b - 1);
        let (done, next) = above.split_at_mut(b * w);
        let edge = &local[(end - 1) * w..end * w];
        for ((n, p), l) in next.iter_mut().zip(&done[(b - 1) * w..]).zip(edge) {
            *n = l.min(*p + (end - first) as f32);
        }
    }
    for b in (1..blocks).rev() {
        let (first, end) = rows(b);
        let (next, done) = below.split_at_mut(b * w);
        let edge = &local[first * w..(first + 1) * w];
        for ((n, p), l) in next[(b - 1) * w..].iter_mut().zip(&done[..w]).zip(edge) {
            *n = l.min(*p + (end - first) as f32);
        }
    }
    Carries { above, below }
}

impl Carries {
    /// Lowers row `k` of the `rows` rows of block `block` to the distances through its neighbours.
    fn apply(&self, row: &mut [f32], block: usize, k: usize, rows: usize) {
        let w = row.len();
        let (up, down) = ((k + 1) as f32, (rows - k) as f32);
        let above = &self.above[block * w..(block + 1) * w];
        let below = &self.below[block * w..(block + 1) * w];
        for ((d, a), b) in row.iter_mut().zip(above).zip(below) {
            *d = d.min(*a + up).min(*b + down);
        }
    }
}

/// Calls `work(block, rows)` for every block of [`BLOCK`] rows of `out`, on bands of blocks.
fn for_each_block(out: &mut [f32], w: usize, work: impl Fn(usize, &mut [f32]) + Sync) {
    let size = w * BLOCK;
    for_each_band_from(MIN_PARALLEL, out, size, |first, band| {
        for (k, block) in band.chunks_mut(size).enumerate() {
            work(first + k, block);
        }
    });
}

/// Block-local column distances of `mask` and what is carried between the blocks.
fn local_columns(mask: &GrayImage) -> (Vec<f32>, Carries) {
    let w = mask.width() as usize;
    let raw = mask.as_raw();
    let mut out = vec![0.0f32; w * mask.height() as usize];
    for_each_block(&mut out, w, |block, rows| {
        sweep_block(&raw[block * BLOCK * w..], rows, w);
    });
    let carried = carries(&out, w);
    (out, carried)
}

/// First pass of [`euclidean`]: for every pixel, the distance to the nearest zero pixel of its column, or
/// `1e20` when the column has none. Row-major, the size of the mask.
#[doc(hidden)]
#[must_use]
pub fn column_distances(mask: &GrayImage) -> Vec<f32> {
    let w = mask.width() as usize;
    if w == 0 || mask.height() == 0 {
        return Vec::new();
    }
    let (mut out, carried) = local_columns(mask);
    for_each_block(&mut out, w, |block, rows| {
        let count = rows.len() / w;
        for (k, row) in rows.chunks_exact_mut(w).enumerate() {
            carried.apply(row, block, k, count);
        }
    });
    out
}

/// Adds the parabola of column `q` to the envelope of the columns before it, up to column `end`.
fn push(stack: &mut Vec<Parabola>, q: i64, squared: i64, start: i64, end: i64) {
    let mut next = Parabola {
        v: q,
        squared,
        from: start,
    };
    while let Some(top) = stack.last() {
        if next.at(top.from) >= top.at(top.from) {
            // The last column at which `top` is at least as low as `next`; it is not before `top.from`.
            let crossing = (q * q - top.v * top.v + squared - top.squared) / (2 * (q - top.v));
            next.from = crossing + 1;
            break;
        }
        stack.pop();
    }
    if next.from < end {
        stack.push(next);
    }
}

/// Squared distances of the run `row[start..end]` of non-zero column distances, from the parabolas of the run
/// and of the zeros on either side of it.
fn run_distances(row: &mut [f32], start: usize, end: usize, stack: &mut Vec<Parabola>) {
    stack.clear();
    let first = start.saturating_sub(1);
    for (q, &g) in (first..).zip(&row[first..(end + 1).min(row.len())]) {
        if g < FAR {
            let squared = i64::from(g as u32) * i64::from(g as u32);
            push(stack, q as i64, squared, start as i64, end as i64);
        }
    }
    if stack.is_empty() {
        row[start..end].fill(FAR);
    }
    let mut to = end;
    for parabola in stack.iter().rev() {
        let (v, squared) = (parabola.v as i32, parabola.squared as f32);
        let from = parabola.from as usize;
        for (x, d) in (from as i32..).zip(&mut row[from..to]) {
            let dx = (x - v) as f32;
            *d = dx * dx + squared;
        }
        to = from;
    }
}

/// Second pass of [`euclidean`]: turns one row of column distances into Euclidean distances.
#[doc(hidden)]
pub fn row_distances(row: &mut [f32]) {
    let mut stack = Vec::new();
    envelope_row(row, &mut stack);
}

/// [`row_distances`] with a stack that is reused from row to row.
fn envelope_row(row: &mut [f32], stack: &mut Vec<Parabola>) {
    let mut start = 0;
    while let Some(skip) = row[start..].iter().position(|g| *g != 0.0) {
        start += skip;
        let end = row[start..]
            .iter()
            .position(|g| *g == 0.0)
            .map_or(row.len(), |n| start + n);
        run_distances(row, start, end, stack);
        for d in &mut row[start..end] {
            *d = d.sqrt();
        }
        start = end;
    }
}

/// Exact Euclidean distance transform, row-major `f32` values.
#[must_use]
pub fn euclidean(mask: &GrayImage) -> Vec<f32> {
    let w = mask.width() as usize;
    if w == 0 || mask.height() == 0 {
        return Vec::new();
    }
    let (mut out, carried) = local_columns(mask);
    for_each_block(&mut out, w, |block, rows| {
        let count = rows.len() / w;
        let mut stack = Vec::with_capacity(w);
        for (k, row) in rows.chunks_exact_mut(w).enumerate() {
            carried.apply(row, block, k, count);
            envelope_row(row, &mut stack);
        }
    });
    out
}
