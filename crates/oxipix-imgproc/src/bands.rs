//! Row bands for kernels that finish in tens of microseconds.

/// Output elements from which the default bands of [`crate::rows`] (four per thread, which balances uneven
/// cores) are used.
const FINE_FROM: usize = 1 << 20;

/// Output elements below which a kernel stays on the calling thread on macOS, whatever the kernel asks for.
///
/// Waking a rayon worker takes tens of microseconds there (OpenCV hands the work to Grand Central Dispatch
/// instead), which is more than the kernels need for a 256 x 256 picture, and a hosted runner shares its cores
/// with other jobs, so a band that is late holds up the whole picture.
const MACOS_MIN: usize = 1 << 18;

/// The threshold in effect: the kernel's own, raised to [`MACOS_MIN`] on macOS.
fn effective(threshold: usize) -> usize {
    if cfg!(target_os = "macos") {
        threshold.max(MACOS_MIN)
    } else {
        threshold
    }
}

/// [`crate::rows::for_each_band_with`] with `threshold`, but one band per thread below [`FINE_FROM`] elements: a small
/// picture is done in microseconds, and every extra band costs a task to schedule and steal. macOS keeps the
/// default bands (four per thread) at every size: with one band per thread the slowest core sets the time.
#[inline(always)]
pub(crate) fn for_each_band<F>(threshold: usize, out: &mut [u8], row_len: usize, work: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let threads =
        *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from));
    let threshold = effective(threshold);
    #[cfg(feature = "parallel")]
    {
        let d: usize = std::env::var("OXI_D").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let rows = out.len() / row_len.max(1);
        if d > 0 && out.len() >= threshold && rows >= 2 {
            let per = rows.div_ceil(threads * d).max(1);
            dynamic(out, row_len, per, threads, &work);
            return;
        }
    }
    let b: usize = std::env::var("OXI_B").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let per_band = if b > 0 { (out.len() / row_len.max(1)).div_ceil(threads * b).max(1) } else { rows_per_band(out.len(), out.len() / row_len.max(1), threads) };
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
fn rows_per_band(len: usize, rows: usize, threads: usize) -> usize {
    if cfg!(target_os = "macos") || len >= FINE_FROM {
        1
    } else {
        rows.div_ceil(threads).max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_outputs_get_one_band_per_thread_and_large_ones_the_default() {
        // macOS keeps the default bands at every size.
        let per_thread = |rows: usize| if cfg!(target_os = "macos") { 1 } else { rows };
        assert_eq!(rows_per_band(1000, 100, 4), per_thread(25));
        assert_eq!(rows_per_band(1000, 3, 4), 1);
        assert_eq!(rows_per_band(FINE_FROM, 4096, 4), 1);
    }

    #[test]
    fn macos_raises_small_thresholds() {
        let want = if cfg!(target_os = "macos") {
            MACOS_MIN
        } else {
            1 << 14
        };
        assert_eq!(effective(1 << 14), want);
        assert_eq!(effective(1 << 22), 1 << 22);
    }
}

/// The bands of `per` rows are claimed one at a time by the calling thread and `threads - 1` pool tasks.
#[cfg(feature = "parallel")]
fn dynamic<F>(out: &mut [u8], row_len: usize, per: usize, threads: usize, work: &F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    let queue = std::sync::Mutex::new(out.chunks_mut(per * row_len).enumerate());
    let drain = || {
        loop {
            let next = queue.lock().unwrap().next();
            let Some((i, band)) = next else { break };
            work(i * per, band);
        }
    };
    let drain = &drain;
    rayon::in_place_scope(|s| {
        for _ in 1..threads {
            s.spawn(move |_| drain());
        }
        drain();
    });
}
