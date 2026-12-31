//! Two-dimensional real FFTs shared by template matching and phase correlation.
//!
//! The forward transform runs one real transform per row, then one complex transform per column of the half
//! spectrum. The spectrum is returned transposed, `width / 2 + 1` rows of `height` values, because its users
//! only multiply spectra element by element; the inverse transform starts from that layout. The transposes are
//! part of the column passes: eight columns (one cache line of complex values per row) are gathered at a time,
//! transformed while they are in cache and written to their place, so no separate transpose pass touches the
//! whole array. Rows and columns run in bands on the rayon pool with the `parallel` feature (see
//! [`for_each_band`]); every band does the same arithmetic as the sequential path, so both give identical
//! results. Callers processing many independent same-sized tiles in parallel can use [`Workspace`] to run
//! cache-resident sequential transforms with zero per-tile allocations. The 1-D transforms come from `zaft`
//! and are planned once per size and thread.

use crate::rows::for_each_band_from;
use num_complex::Complex;
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;
use zaft::{C2RFftExecutor, FftExecutor, R2CFftExecutor, Zaft};

type Complex1d = Arc<dyn FftExecutor<f32> + Send + Sync>;

/// The transforms of one `width x height` plane.
#[derive(Clone)]
struct Plans {
    rows: Arc<dyn R2CFftExecutor<f32> + Send + Sync>,
    rows_inverse: Arc<dyn C2RFftExecutor<f32> + Send + Sync>,
    columns: Complex1d,
    columns_inverse: Complex1d,
}

thread_local! {
    /// Plans already made on this thread, by `(width, height)`.
    static PLANS: RefCell<HashMap<(usize, usize), Plans>> = RefCell::new(HashMap::new());
}

fn plans(width: usize, height: usize) -> Plans {
    let make = || Plans {
        rows: Zaft::make_r2c_fft_f32(width).expect("a valid length"),
        rows_inverse: Zaft::make_c2r_fft_f32(width).expect("a valid length"),
        columns: Zaft::make_forward_fft_f32(height).expect("a valid length"),
        columns_inverse: Zaft::make_inverse_fft_f32(height).expect("a valid length"),
    };
    PLANS.with_borrow_mut(|cache| cache.entry((width, height)).or_insert_with(make).clone())
}

/// Scratch of `len` complex values.
fn scratch(len: usize) -> Vec<Complex<f32>> {
    vec![Complex::new(0.0, 0.0); len]
}

/// Number of complex values in the half spectrum of a row of `width` reals.
const fn half_len(width: usize) -> usize {
    width / 2 + 1
}

/// Elements (complex values) from which a pass runs on the pool: one costs tens of nanoseconds, so a band of this
/// size outlasts the cost of waking a worker.
const PARALLEL_FROM: usize = 1 << 14;

fn for_each_band<T, F>(out: &mut [T], row_len: usize, work: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    for_each_band_from(PARALLEL_FROM, out, row_len, work);
}

/// Columns (or rows) moved together: one cache line of complex values.
const TILE: usize = 8;

/// Transposes columns `picked` of the row-major `src` (rows of `row_len`) into `out`, one row of `out_len`
/// values per picked column: `out[k * out_len + y] = src[y * row_len + picked.start + k]`.
fn gather(
    src: &[Complex<f32>],
    row_len: usize,
    picked: std::ops::Range<usize>,
    out: &mut [Complex<f32>],
    out_len: usize,
) {
    for (y, row) in src.chunks_exact(row_len).enumerate() {
        for (k, value) in row[picked.clone()].iter().enumerate() {
            out[k * out_len + y] = *value;
        }
    }
}

/// Gathers `TILE` (or fewer) columns of `rows[..filled * cols]`, zero-pads rows `filled..height`, and runs
/// the forward column transform in place.
fn forward_column_block(
    rows: &[Complex<f32>],
    (cols, filled, height): (usize, usize, usize),
    first_col: usize,
    block: &mut [Complex<f32>],
    plan: &dyn FftExecutor<f32>,
    work: &mut [Complex<f32>],
) {
    let n = block.len() / height;
    gather(
        &rows[..filled * cols],
        cols,
        first_col..first_col + n,
        block,
        height,
    );
    for column in block.chunks_exact_mut(height) {
        if filled < height {
            column[filled..].fill(Complex::new(0.0, 0.0));
        }
        plan.execute_with_scratch(column, work)
            .expect("lengths match the plan");
    }
}

/// Mutable scratch buffers for [`inverse_row_block`].
struct RowOut<'a> {
    gathered: &'a mut [Complex<f32>],
    block: &'a mut [f32],
    scratch: &'a mut [Complex<f32>],
}

/// Gathers up to `TILE` rows of the transposed spectrum, runs the inverse row transform, scales by `scale`,
/// and passes each finished row to `finish(y, row)`.
fn inverse_row_block(
    spectrum: &[Complex<f32>],
    (width, height): (usize, usize),
    (first_row, scale): (usize, f32),
    work: RowOut<'_>,
    plan: &dyn C2RFftExecutor<f32>,
    mut finish: impl FnMut(usize, &[f32]),
) {
    let cols = half_len(width);
    let n = work.block.len() / width;
    gather(
        spectrum,
        height,
        first_row..first_row + n,
        work.gathered,
        cols,
    );
    for (j, (out, input)) in work
        .block
        .chunks_exact_mut(width)
        .zip(work.gathered.chunks_exact(cols))
        .enumerate()
    {
        plan.execute_with_scratch(input, out, work.scratch)
            .expect("lengths match the plan");
        out.iter_mut().for_each(|v| *v *= scale);
        finish(first_row + j, out);
    }
}

/// Reusable sequential workspace for 2D real FFTs of one fixed `(width, height)` size.
pub(crate) struct Workspace {
    width: usize,
    height: usize,
    plans: Plans,
    row_real: Vec<f32>,
    rows_half: Vec<Complex<f32>>,
    row_scratch: Vec<Complex<f32>>,
    col_scratch: Vec<Complex<f32>>,
    inv_col_scratch: Vec<Complex<f32>>,
    inv_row_scratch: Vec<Complex<f32>>,
    gathered: Vec<Complex<f32>>,
    out_block: Vec<f32>,
}

impl Workspace {
    /// Allocates reusable plans and scratch buffers for `width x height` real FFTs.
    pub(crate) fn new(width: usize, height: usize) -> Self {
        let cols = half_len(width);
        let plans = plans(width, height);
        Self {
            width,
            height,
            row_real: vec![0.0f32; width],
            rows_half: scratch(height * cols),
            row_scratch: scratch(plans.rows.complex_scratch_length()),
            col_scratch: scratch(plans.columns.scratch_length()),
            inv_col_scratch: scratch(plans.columns_inverse.scratch_length()),
            inv_row_scratch: scratch(plans.rows_inverse.complex_scratch_length()),
            gathered: scratch(TILE * cols),
            out_block: vec![0.0f32; TILE * width],
            plans,
        }
    }

    /// Number of complex elements in a transposed half-spectrum buffer for this workspace.
    pub(crate) const fn spectrum_len(&self) -> usize {
        half_len(self.width) * self.height
    }

    /// Forward-transforms a `width x height` plane whose first `filled` rows come from `fill(y, row)` into
    /// `spectrum` (length [`Self::spectrum_len`]).
    pub(crate) fn forward_into(
        &mut self,
        filled: usize,
        spectrum: &mut [Complex<f32>],
        mut fill: impl FnMut(usize, &mut [f32]),
    ) {
        let cols = half_len(self.width);
        for (y, out) in self.rows_half[..filled * cols]
            .chunks_exact_mut(cols)
            .enumerate()
        {
            fill(y, &mut self.row_real);
            self.plans
                .rows
                .execute_with_scratch(&self.row_real, out, &mut self.row_scratch)
                .expect("lengths match the plan");
        }
        let shape = (cols, filled, self.height);
        for (start, block) in spectrum.chunks_mut(TILE * self.height).enumerate() {
            forward_column_block(
                &self.rows_half,
                shape,
                start * TILE,
                block,
                self.plans.columns.as_ref(),
                &mut self.col_scratch,
            );
        }
    }

    /// Inverse-transforms `spectrum` in place and calls `finish(y, row)` for the first `valid_rows` rows,
    /// scaled by `scale`. Rows `>= valid_rows` are skipped.
    pub(crate) fn inverse_rows(
        &mut self,
        spectrum: &mut [Complex<f32>],
        valid_rows: usize,
        scale: f32,
        mut finish: impl FnMut(usize, &[f32]),
    ) {
        for column in spectrum.chunks_exact_mut(self.height) {
            self.plans
                .columns_inverse
                .execute_with_scratch(column, &mut self.inv_col_scratch)
                .expect("lengths match the plan");
        }
        let mut first_row = 0;
        while first_row < valid_rows {
            let n = (valid_rows - first_row).min(TILE);
            let work = RowOut {
                gathered: &mut self.gathered,
                block: &mut self.out_block[..n * self.width],
                scratch: &mut self.inv_row_scratch,
            };
            inverse_row_block(
                spectrum,
                (self.width, self.height),
                (first_row, scale),
                work,
                self.plans.rows_inverse.as_ref(),
                &mut finish,
            );
            first_row += n;
        }
    }
}

/// Forward transform of a `width x height` real plane whose first `filled` rows come from `fill(y, row)`
/// (`fill` writes the whole row; the rows below are zero). The result is the transposed half spectrum:
/// `width / 2 + 1` rows of `height` values.
pub(crate) fn forward<F>(width: usize, height: usize, filled: usize, fill: F) -> Vec<Complex<f32>>
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let cols = half_len(width);
    let plans = plans(width, height);
    let mut rows = scratch(filled * cols);
    for_each_band(&mut rows, cols, |first, band| {
        let mut row = vec![0.0f32; width];
        let mut work = scratch(plans.rows.complex_scratch_length());
        for (y, out) in band.chunks_exact_mut(cols).enumerate() {
            fill(first + y, &mut row);
            plans
                .rows
                .execute_with_scratch(&row, out, &mut work)
                .expect("lengths match the plan");
        }
    });
    let mut spectrum = scratch(cols * height);
    let shape = (cols, filled, height);
    for_each_band(&mut spectrum, height, |first, band| {
        let mut work = scratch(plans.columns.scratch_length());
        for (start, block) in band.chunks_mut(TILE * height).enumerate() {
            forward_column_block(
                &rows,
                shape,
                first + start * TILE,
                block,
                plans.columns.as_ref(),
                &mut work,
            );
        }
    });
    spectrum
}

/// Inverse of [`forward`]. `prepare(first_column, columns)` first gets each band of the transposed spectrum to
/// fill in (for example with a product of two spectra); each finished row `y` of the plane, already multiplied
/// by `scale` (`1 / (width * height)` undoes the forward transform), is then shown to `finish(y, row)`.
pub(crate) fn inverse<P, R>(
    mut spectrum: Vec<Complex<f32>>,
    (width, height): (usize, usize),
    scale: f32,
    prepare: P,
    finish: R,
) -> Vec<f32>
where
    P: Fn(usize, &mut [Complex<f32>]) + Sync,
    R: Fn(usize, &[f32]) + Sync,
{
    let cols = half_len(width);
    let plans = plans(width, height);
    for_each_band(&mut spectrum, height, |first, band| {
        prepare(first, band);
        let mut work = scratch(plans.columns_inverse.scratch_length());
        for column in band.chunks_exact_mut(height) {
            plans
                .columns_inverse
                .execute_with_scratch(column, &mut work)
                .expect("lengths match the plan");
        }
    });
    let mut plane = vec![0.0f32; width * height];
    for_each_band(&mut plane, width, |first, band| {
        let mut work_scratch = scratch(plans.rows_inverse.complex_scratch_length());
        let mut gathered = scratch(TILE * cols);
        for (start, block) in band.chunks_mut(TILE * width).enumerate() {
            let work = RowOut {
                gathered: &mut gathered,
                block,
                scratch: &mut work_scratch,
            };
            inverse_row_block(
                &spectrum,
                (width, height),
                (first + start * TILE, scale),
                work,
                plans.rows_inverse.as_ref(),
                |y, out| finish(y, out),
            );
        }
    });
    plane
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[rstest]
    #[case(16, 12, 12)]
    #[case(15, 9, 5)]
    #[case(1, 1, 1)]
    #[case(30, 25, 0)]
    fn inverse_undoes_forward(#[case] width: usize, #[case] height: usize, #[case] filled: usize) {
        let value = |x: usize, y: usize| ((x * 7 + y * 13) % 11) as f32 - 5.0;
        let spectrum = forward(width, height, filled, |y, row| {
            row.iter_mut()
                .enumerate()
                .for_each(|(x, v)| *v = value(x, y));
        });
        assert_eq!(spectrum.len(), half_len(width) * height);
        let seen = std::sync::Mutex::new(Vec::new());
        let scale = 1.0 / (width * height) as f32;
        let plane = inverse(
            spectrum,
            (width, height),
            scale,
            |_, _| {},
            |y, row| seen.lock().unwrap().push((y, row.len())),
        );
        for (i, v) in plane.iter().enumerate() {
            let (x, y) = (i % width, i / width);
            let want = if y < filled { value(x, y) } else { 0.0 };
            assert!((v - want).abs() < 1e-4, "{x} {y}: {v} vs {want}");
        }
        let mut seen = seen.into_inner().unwrap();
        seen.sort_unstable();
        assert_eq!(seen, (0..height).map(|y| (y, width)).collect::<Vec<_>>());
    }

    #[rstest]
    #[case(16, 12, 12, 12)]
    #[case(15, 11, 6, 9)]
    #[case(18, 10, 4, 10)]
    fn workspace_inverse_undoes_forward(
        #[case] width: usize,
        #[case] height: usize,
        #[case] filled: usize,
        #[case] valid_rows: usize,
    ) {
        let value = |x: usize, y: usize| ((x * 7 + y * 13) % 11) as f32 - 5.0;
        let mut ws = Workspace::new(width, height);
        let mut spectrum = vec![Complex::new(99.0, -99.0); ws.spectrum_len()];
        ws.forward_into(filled, &mut spectrum, |y, row| {
            row.iter_mut()
                .enumerate()
                .for_each(|(x, v)| *v = value(x, y));
        });
        let scale = 1.0 / (width * height) as f32;
        let mut seen = Vec::new();
        ws.inverse_rows(&mut spectrum, valid_rows, scale, |y, row| {
            for (x, &v) in row.iter().enumerate() {
                let want = if y < filled { value(x, y) } else { 0.0 };
                assert!((v - want).abs() < 1e-4, "{x} {y}: {v} vs {want}");
            }
            seen.push(y);
        });
        assert_eq!(seen, (0..valid_rows).collect::<Vec<_>>());
    }
}
