//! Row bands for kernels that finish in tens of microseconds.

#[cfg(all(feature = "parallel", target_vendor = "apple"))]
mod simd;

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
    #[cfg(all(target_vendor = "apple", feature = "parallel", not(test)))]
    if row_len > 0 && out.len() >= threshold {
        return dispatch_bands(out, row_len, threads, work);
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
#[cfg(all(feature = "parallel", any(target_vendor = "apple", test)))]
const BANDS_PER_THREAD: usize = 4;

/// Calls `each(i)` for every `i < count` through `parallel`, which may run the calls on any threads but returns
/// only when all are done. A panic of one call is held back until the others finished, then raised again here (the
/// first one if several panicked), as it would be without the detour: unwinding must not cross the C frames of
/// the dispatch library.
#[cfg(all(feature = "parallel", any(target_vendor = "apple", test)))]
fn run_catching<P>(count: usize, each: impl Fn(usize) + Sync, parallel: P)
where
    P: FnOnce(usize, &(dyn Fn(usize) + Sync)),
{
    let first = std::sync::Mutex::new(None);
    parallel(count, &|i| {
        if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| each(i))) {
            // A poisoned lock cannot happen (nothing panics while holding it), but the payload is still wanted.
            first
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .get_or_insert(payload);
        }
    });
    let payload = first
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(payload) = payload {
        std::panic::resume_unwind(payload);
    }
}

/// Calls `work(first_row, band)` on bands of whole rows of `out`, each band once, through `parallel` (see
/// [`run_catching`]).
#[cfg(all(feature = "parallel", any(target_vendor = "apple", test)))]
fn claim_bands<F, P>(out: &mut [u8], row_len: usize, threads: usize, work: F, parallel: P)
where
    F: Fn(usize, &mut [u8]) + Sync,
    P: FnOnce(usize, &(dyn Fn(usize) + Sync)),
{
    let per_band = (out.len() / row_len)
        .div_ceil(threads * BANDS_PER_THREAD)
        .max(1);
    // Every band sits in its own slot, taken by the iteration with its number.
    let bands: Vec<_> = out
        .chunks_mut(per_band * row_len)
        .map(|rows| std::sync::Mutex::new(Some(rows)))
        .collect();
    run_catching(
        bands.len(),
        |band| {
            let rows = bands[band]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(rows) = rows {
                work(band * per_band, rows);
            }
        },
        parallel,
    );
}

/// Runs the bands of `out` on Grand Central Dispatch, whose workers the system keeps warm and shares between the
/// processes (rayon's take tens of microseconds to wake up here).
#[cfg(all(feature = "parallel", target_vendor = "apple"))]
fn dispatch_bands<F>(out: &mut [u8], row_len: usize, threads: usize, work: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    claim_bands(out, row_len, threads, work, simd::apply);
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

    /// Fills every row of the band with a value that depends on the number of the row.
    #[cfg(feature = "parallel")]
    fn stamp<const N: usize>(first: usize, band: &mut [u8]) {
        for (k, row) in band.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            row.fill(((first + k) % 251) as u8 + 1);
        }
    }

    /// What [`stamp`] leaves in `rows` rows of `N` bytes.
    #[cfg(feature = "parallel")]
    fn stamped<const N: usize>(rows: usize) -> Vec<u8> {
        (0..rows).flat_map(|r| [(r % 251) as u8 + 1; N]).collect()
    }

    #[cfg(feature = "parallel")]
    fn sequential(count: usize, each: &(dyn Fn(usize) + Sync)) {
        (0..count).for_each(each);
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn every_band_is_claimed_once_whatever_the_picture() {
        for rows in [1, 2, 7, 64, 333] {
            let mut out = vec![0u8; rows * 5];
            claim_bands(&mut out, 5, 3, stamp::<5>, sequential);
            assert_eq!(out, stamped::<5>(rows), "{rows} rows");
        }
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn the_first_panic_is_raised_again_after_all_calls_ran() {
        let ran = std::sync::atomic::AtomicUsize::new(0);
        let caught = std::panic::catch_unwind(|| {
            run_catching(
                4,
                |i| {
                    ran.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    assert!(!(1..=2).contains(&i), "band {i}");
                },
                sequential,
            );
        });
        let payload = caught.expect_err("the panic must propagate");
        assert_eq!(payload.downcast_ref::<String>().unwrap(), "band 1");
        assert_eq!(ran.into_inner(), 4);
    }

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn grand_central_dispatch_claims_every_band_once() {
        let mut out = vec![0u8; 300 * 7];
        dispatch_bands(&mut out, 7, 4, stamp::<7>);
        assert_eq!(out, stamped::<7>(300));
    }

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    #[test]
    #[should_panic(expected = "band failed")]
    fn a_panic_in_a_dispatched_band_reaches_the_caller() {
        let mut out = vec![0u8; 64];
        dispatch_bands(&mut out, 4, 4, |first, _| {
            assert!(first != 8, "band failed");
        });
    }
}
