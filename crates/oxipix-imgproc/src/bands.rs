//! Row bands for kernels that finish in tens of microseconds.

/// Output elements from which the default bands of [`crate::rows`] (four per thread, which balances uneven
/// cores) are used.
const FINE_FROM: usize = 1 << 20;

/// [`crate::rows::for_each_band_with`] with `threshold`, but one band per thread below [`FINE_FROM`] elements: a small
/// picture is done in microseconds, and every extra band costs a task to schedule and steal.
#[inline(always)]
pub(crate) fn for_each_band<F>(threshold: usize, out: &mut [u8], row_len: usize, work: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let rows = out.len() / row_len.max(1);
    let per_band = if out.len() >= FINE_FROM {
        1
    } else {
        let threads =
            *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from));
        rows.div_ceil(threads).max(1)
    };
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
