//! Row bands for kernels that finish in tens of microseconds.

/// Output elements from which the default bands of [`crate::rows`] (four per thread, which balances uneven
/// cores) are used.
const FINE_FROM: usize = 1 << 20;

/// Output elements below which a kernel stays on the calling thread on macOS, whatever the kernel asks for.
///
/// Waking a rayon worker takes tens of microseconds there (OpenCV hands the work to Grand Central Dispatch
/// instead), which is more than the kernels need for a 256 x 256 picture.
#[cfg(target_os = "macos")]
const MACOS_MIN: usize = 1 << 18;

/// The threshold in effect: the kernel's own, raised to [`MACOS_MIN`] on macOS.
#[cfg(target_os = "macos")]
fn effective(threshold: usize) -> usize {
    threshold.max(MACOS_MIN)
}

/// The threshold in effect: the kernel's own (macOS raises it).
#[cfg(not(target_os = "macos"))]
fn effective(threshold: usize) -> usize {
    threshold
}

/// [`crate::rows::for_each_band_with`] with `threshold`, but one band per thread below [`FINE_FROM`] elements: a small
/// picture is done in microseconds, and every extra band costs a task to schedule and steal.
///
/// macOS runs the bands with [`claim_bands`] instead: its pool takes long to wake up and its cores are shared, so
/// the calling thread does its part at once and no band waits for a particular thread.
#[inline(always)]
pub(crate) fn for_each_band<F>(threshold: usize, out: &mut [u8], row_len: usize, work: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let threads =
        *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from));
    let threshold = effective(threshold);
    #[cfg(all(target_os = "macos", feature = "parallel", not(test)))]
    if row_len > 0 && out.len() >= threshold {
        return claim_bands(out, row_len, work);
    }
    let per_band = rows_per_band(out.len(), out.len() / row_len.max(1), threads);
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
    if len >= FINE_FROM {
        1
    } else {
        rows.div_ceil(threads).max(1)
    }
}

/// Bands per thread of [`claim_bands`]: many enough that a thread that arrives late still finds some.
#[cfg(all(feature = "parallel", any(target_os = "macos", test)))]
const BANDS_PER_THREAD: usize = 8;

/// Calls `work(first_row, band)` on bands of whole rows of `out`. The calling thread and one pool task per
/// other thread of the pool each take the next unclaimed band until none is left.
#[cfg(all(feature = "parallel", any(target_os = "macos", test)))]
fn claim_bands<F>(out: &mut [u8], row_len: usize, work: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    let threads = rayon::current_num_threads();
    let per_band = (out.len() / row_len)
        .div_ceil(threads * BANDS_PER_THREAD)
        .max(1);
    let queue = std::sync::Mutex::new(out.chunks_mut(per_band * row_len).enumerate());
    let drain = || {
        loop {
            // A poisoned lock only means that another band panicked; the iterator inside is still sound.
            let next = queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next();
            let Some((band, rows)) = next else { break };
            work(band * per_band, rows);
        }
    };
    let drain = &drain;
    rayon::in_place_scope(|scope| {
        for _ in 1..threads {
            scope.spawn(move |_| drain());
        }
        drain();
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_outputs_get_one_band_per_thread_and_large_ones_the_default() {
        assert_eq!(rows_per_band(1000, 100, 4), 25);
        assert_eq!(rows_per_band(1000, 3, 4), 1);
        assert_eq!(rows_per_band(FINE_FROM, 4096, 4), 1);
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn thresholds_are_the_kernels_own_off_macos() {
        assert_eq!(effective(1 << 14), 1 << 14);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn macos_raises_small_thresholds() {
        assert_eq!(effective(1 << 14), MACOS_MIN);
        assert_eq!(effective(1 << 22), 1 << 22);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn every_band_is_claimed_once_whatever_the_picture() {
        for rows in [1, 2, 7, 64, 333] {
            let mut out = vec![0u8; rows * 5];
            claim_bands(&mut out, 5, |first, band| {
                for (k, row) in band.as_chunks_mut::<5>().0.iter_mut().enumerate() {
                    row.fill(((first + k) % 251) as u8 + 1);
                }
            });
            let want: Vec<u8> = (0..rows).flat_map(|r| [(r % 251) as u8 + 1; 5]).collect();
            assert_eq!(out, want, "{rows} rows");
        }
    }
}
