//! Two-dimensional real FFTs shared by template matching and phase correlation.
//!
//! The forward transform runs one real transform per row, then one complex transform per column of the half
//! spectrum. The spectrum is returned transposed, `width / 2 + 1` rows of `height` values, because its users
//! only multiply spectra element by element; the inverse transform starts from that layout. The transposes are
//! part of the column passes: eight columns (one cache line of complex values per row) are gathered at a time,
//! transformed while they are in cache and written to their place, so no separate transpose pass touches the
//! whole array. Rows and columns run in bands on the rayon pool with the `parallel` feature (see
//! [`for_each_band`]); every band does the same arithmetic as the sequential path, so both give identical
//! results. The 1-D transforms come from `zaft` and are planned once per size and thread.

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

/// Forward transform of a `width x height` real plane whose first `filled` rows come from `fill(y, row)`
/// (`fill` writes the whole row; the rows below are zero). The result is the transposed half spectrum:
/// `width / 2 + 1` rows of `height` values.
pub(crate) fn forward<F>(width: usize, height: usize, filled: usize, fill: F) -> Vec<Complex<f32>>
where
    F: Fn(usize, &mut [f32]) + Sync,
{
    let cols = half_len(width);
    let plans = plans(width, height);
    let mut rows = vec![Complex::new(0.0, 0.0); filled * cols];
    for_each_band(&mut rows, cols, |first, band| {
        let mut row = vec![0.0f32; width];
        let mut scratch = scratch(plans.rows.complex_scratch_length());
        for (y, out) in band.chunks_exact_mut(cols).enumerate() {
            fill(first + y, &mut row);
            plans
                .rows
                .execute_with_scratch(&row, out, &mut scratch)
                .expect("lengths match the plan");
        }
    });
    let mut spectrum = vec![Complex::new(0.0, 0.0); cols * height];
    for_each_band(&mut spectrum, height, |first, band| {
        let mut scratch = scratch(plans.columns.scratch_length());
        for (start, block) in band.chunks_mut(TILE * height).enumerate() {
            let first_col = first + start * TILE;
            let n = block.len() / height;
            gather(&rows, cols, first_col..first_col + n, block, height);
            for column in block.chunks_exact_mut(height) {
                plans
                    .columns
                    .execute_with_scratch(column, &mut scratch)
                    .expect("lengths match the plan");
            }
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
        let mut scratch = scratch(plans.columns_inverse.scratch_length());
        for column in band.chunks_exact_mut(height) {
            plans
                .columns_inverse
                .execute_with_scratch(column, &mut scratch)
                .expect("lengths match the plan");
        }
    });
    let mut plane = vec![0.0f32; width * height];
    for_each_band(&mut plane, width, |first, band| {
        let mut scratch = scratch(plans.rows_inverse.complex_scratch_length());
        let mut gathered = vec![Complex::new(0.0, 0.0); TILE * cols];
        for (start, block) in band.chunks_mut(TILE * width).enumerate() {
            let first_row = first + start * TILE;
            let n = block.len() / width;
            gather(
                &spectrum,
                height,
                first_row..first_row + n,
                &mut gathered,
                cols,
            );
            for (j, (out, input)) in block
                .chunks_exact_mut(width)
                .zip(gathered.chunks_exact(cols))
                .enumerate()
            {
                plans
                    .rows_inverse
                    .execute_with_scratch(input, out, &mut scratch)
                    .expect("lengths match the plan");
                out.iter_mut().for_each(|v| *v *= scale);
                finish(first_row + j, out);
            }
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
}
