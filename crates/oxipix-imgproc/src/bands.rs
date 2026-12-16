//! Row bands for kernels that finish in tens of microseconds.

mod helped;
mod simd;

pub(crate) use simd::{OutBuf, filled};

/// Output elements from which the default bands of [`crate::rows`] (four per thread, which balances uneven
/// cores) are used.
const FINE_FROM: usize = 1 << 20;

/// Output elements below which a kernel stays on the calling thread on macOS, whatever the kernel asks for.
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

/// Calls `work(first_row, band)` on bands of whole rows of `out`, one band per thread below [`FINE_FROM`]
/// elements and four per thread above.
///
/// On Apple targets with `parallel` and `apple-pool` (on by default), bands run on a spinning-then-parking worker
/// pool using ~32K-byte stripes. Without `apple-pool`, or elsewhere, they take the portable path of [`crate::rows`].
#[inline(always)]
pub(crate) fn for_each_band<'a, F>(
    threshold: usize,
    out: OutBuf<'a>,
    row_len: usize,
    work: F,
) -> &'a mut [u8]
where
    F: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    let threshold = effective(threshold);
    #[cfg(all(
        feature = "apple-pool",
        feature = "parallel",
        target_vendor = "apple",
        not(test)
    ))]
    if row_len > 0 && out.len() >= threshold {
        return dispatch_bands(out, row_len, work);
    }
    let per_band = rows_per_band(out.len(), out.len() / row_len.max(1), pool_threads());
    // Rows of `per_band` rows each, so that the bands of the shared splitting are whole numbers of them.
    let piece = row_len * per_band;
    simd::run_rows(out, threshold, piece, false, &|first, band| {
        work(first * per_band, band)
    })
}

/// [`for_each_band`] for kernels that finish within some tens of microseconds, where waking the pool is a large
/// part of the time: on the portable path the calling thread takes bands too, two per thread (four from
/// [`FINE_FROM`] elements). The Apple pool, whose workers spin, is used as in [`for_each_band`].
#[inline(always)]
pub(crate) fn for_each_short_band<'a, F>(
    threshold: usize,
    out: OutBuf<'a>,
    row_len: usize,
    work: F,
) -> &'a mut [u8]
where
    F: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    #[cfg(all(
        feature = "apple-pool",
        feature = "parallel",
        target_vendor = "apple",
        not(test)
    ))]
    return for_each_band(threshold, out, row_len, work);
    #[cfg(not(all(
        feature = "apple-pool",
        feature = "parallel",
        target_vendor = "apple",
        not(test)
    )))]
    {
        let rows = out.len() / row_len.max(1);
        let per_band = rows_per_short_band(out.len(), rows, pool_threads());
        simd::run_rows(
            out,
            effective(threshold),
            row_len * per_band,
            true,
            &|offset, band| work(offset / row_len.max(1), band),
        )
    }
}

/// Threads of the machine, read once: the query is not free on Linux.
fn pool_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from))
}

/// Rows in each band of [`for_each_short_band`].
#[cfg(any(
    test,
    not(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))
))]
fn rows_per_short_band(len: usize, rows: usize, threads: usize) -> usize {
    let per_thread = if len >= FINE_FROM { 4 } else { 2 };
    rows.div_ceil(per_thread * threads).max(1)
}

/// Rows in each band of an output of `len` elements and `rows` rows for `threads` threads.
fn rows_per_band(len: usize, rows: usize, threads: usize) -> usize {
    if len >= FINE_FROM {
        1
    } else {
        rows.div_ceil(threads).max(1)
    }
}

/// Rows per stripe for ~32K-byte work-stealing chunks (at most 128 stripes).
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
fn stripe_rows(len: usize, row_len: usize) -> usize {
    (len / row_len)
        .div_ceil((len / (1 << 15)).clamp(1, 128))
        .max(1)
}

/// Runs the bands of `out` on the Apple spinning-then-parking pool.
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
fn dispatch_bands<'a, F>(out: OutBuf<'a>, row_len: usize, work: F) -> &'a mut [u8]
where
    F: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    let stripe = stripe_rows(out.len(), row_len);
    simd::apply_bands(out, row_len, stripe, &work)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    use std::sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    };

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    static TEST_SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn short_jobs_get_two_bands_per_thread_and_large_ones_four() {
        assert_eq!(rows_per_short_band(1000, 160, 4), 20);
        assert_eq!(rows_per_short_band(FINE_FROM, 160, 4), 10);
        assert_eq!(rows_per_short_band(1000, 0, 4), 1);
    }

    #[test]
    fn small_outputs_get_one_band_per_thread_and_large_ones_the_default() {
        assert_eq!(rows_per_band(1000, 100, 4), 25);
        assert_eq!(rows_per_band(1000, 3, 4), 1);
        assert_eq!(rows_per_band(FINE_FROM, 4096, 4), 1);
    }

    /// Counts the bands `for_each_band` hands out for `len` bytes of 64-byte rows at the given threshold. Runs the
    /// portable path in every configuration, because the Apple pool is bypassed in tests.
    fn bands_for(threshold: usize, len: usize) -> usize {
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let out = filled(len, |buf| {
            for_each_band(threshold, buf, 64, |first, band| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                band.write_rows(64, |k, row| {
                    let v = ((first + k) % 251) as u8 + 1;
                    row.fill_chunks::<1>(|_, d| d[0] = v)
                })
            })
        });
        let expected: Vec<u8> = (0..len / 64)
            .flat_map(|r| [(r % 251) as u8 + 1; 64])
            .collect();
        assert_eq!(out, expected);
        calls.into_inner()
    }

    #[test]
    fn fallback_path_fills_every_row_and_honours_the_production_threshold() {
        // Below the effective threshold: one band, whatever the features.
        assert_eq!(bands_for(usize::MAX, 1 << 19), 1);
        // At or above it: the same threshold that production uses splits the work when `parallel` is on.
        let bands = bands_for(1 << 10, 1 << 19);
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        assert_eq!(bands > 1, cfg!(feature = "parallel") && threads > 1);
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
    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    fn stamp<const N: usize>(first: usize, band: OutBuf<'_>) -> &mut [u8] {
        band.write_rows(N, |k, row| {
            let v = ((first + k) % 251) as u8 + 1;
            row.fill_chunks::<1>(|_, d| d[0] = v)
        })
    }

    /// What [`stamp`] leaves in `rows` rows of `N` bytes.
    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    fn stamped<const N: usize>(rows: usize) -> Vec<u8> {
        (0..rows).flat_map(|r| [(r % 251) as u8 + 1; N]).collect()
    }

    /// Dispatches `256 * 1024` bytes while recording whether a worker thread ran any band.
    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    fn run_parallel_stamp_checked() {
        let caller = std::thread::current().id();
        let worker_ran = AtomicBool::new(false);
        let out = filled(256 * 1024, |buf| {
            dispatch_bands(buf, 64, |first, band| {
                if std::thread::current().id() != caller {
                    worker_ran.store(true, Ordering::Relaxed);
                } else if first == 0 {
                    let deadline =
                        std::time::Instant::now() + std::time::Duration::from_millis(100);
                    while !worker_ran.load(Ordering::Relaxed)
                        && std::time::Instant::now() < deadline
                    {
                        std::thread::yield_now();
                    }
                }
                stamp::<64>(first, band)
            })
        });
        assert_eq!(out, stamped::<64>(4096));
        assert!(
            worker_ran.load(Ordering::Relaxed)
                || std::thread::available_parallelism().map_or(1, usize::from) <= 1
        );
    }

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn pool_claims_every_band_once() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        run_parallel_stamp_checked();
    }

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    fn panic_in_second_band() {
        let _ = filled(256 * 1024, |buf| {
            dispatch_bands(buf, 64, |first, band| {
                assert!(first == 0, "band failed");
                stamp::<64>(first, band)
            })
        });
    }

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    #[test]
    #[should_panic(expected = "band failed")]
    fn a_panic_in_a_dispatched_band_reaches_the_caller() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        panic_in_second_band();
    }

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn pool_recovers_after_panic_and_keeps_using_workers() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let panicked = std::panic::catch_unwind(panic_in_second_band);
        assert!(panicked.is_err());
        run_parallel_stamp_checked();
    }

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn nested_and_single_band_calls_run_inline() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let tiny = filled(64, |buf| dispatch_bands(buf, 8, stamp::<8>));
        assert_eq!(tiny, stamped::<8>(8));

        let outer = filled(256 * 1024, |buf| {
            dispatch_bands(buf, 64, |first, band| {
                let inner = filled(128, |ibuf| dispatch_bands(ibuf, 8, stamp::<8>));
                assert_eq!(inner, stamped::<8>(16));
                stamp::<64>(first, band)
            })
        });
        assert_eq!(outer, stamped::<64>(4096));
    }

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn contended_caller_runs_inline_and_workers_wake_after_parking() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let _warm = filled(256 * 1024, |buf| dispatch_bands(buf, 64, stamp::<64>));
        std::thread::sleep(std::time::Duration::from_millis(2));

        let gate = std::sync::Barrier::new(2);
        let out = std::thread::scope(|s| {
            let contender = s.spawn(|| {
                gate.wait();
                let inner = filled(256 * 1024, |buf| dispatch_bands(buf, 64, stamp::<64>));
                assert_eq!(inner, stamped::<64>(4096));
            });
            let out = filled(256 * 1024, |buf| {
                dispatch_bands(buf, 64, |first, band| {
                    if first == 0 {
                        gate.wait();
                    } else {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    stamp::<64>(first, band)
                })
            });
            contender.join().unwrap();
            out
        });
        assert_eq!(out, stamped::<64>(4096));
    }
}
