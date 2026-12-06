//! Row bands for kernels that finish in tens of microseconds.

/// Output elements from which the default bands of [`crate::rows`] (four per thread, which balances uneven
/// cores) are used.
fn env(name: &str, default: usize) -> usize {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}
const FINE_FROM_DEFAULT: usize = 1 << 20;

/// [`crate::rows::for_each_band_with`] with `threshold`, but one band per thread below [`FINE_FROM`] elements: a small
/// picture is done in microseconds, and every extra band costs a task to schedule and steal.
#[inline(always)]
pub(crate) fn for_each_band<F>(threshold: usize, out: &mut [u8], row_len: usize, work: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    let threshold = env("OXI_T", threshold);
    let fine = env("OXI_F", FINE_FROM_DEFAULT);
    let b = env("OXI_B", 0);
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let threads =
        *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from));
    let per_band = rows_per_band(out.len(), out.len() / row_len.max(1), threads, fine, b);
    // Rows of `per_band` rows each, so that the bands of the shared splitting are whole numbers of them.
    let (row_len, work) = (row_len * per_band, |first, band: &mut [u8]| {
        work(first * per_band, band)
    });
    // The tests of the rows force the threshold through the shared function.
    #[cfg(test)]
    {
        let _ = threshold;
        crate::rows::for_each_band(out, row_len, work);
    }
    #[cfg(not(test))]
    crate::rows::for_each_band_with(threshold, out, row_len, work);
}

/// Rows in each band of an output of `len` elements and `rows` rows for `threads` threads.
fn rows_per_band(len: usize, rows: usize, threads: usize, fine: usize, b: usize) -> usize {
    if b > 0 {
        rows.div_ceil(threads * b).max(1)
    } else if len >= fine {
        1
    } else {
        rows.div_ceil(threads).max(1)
    }
}

