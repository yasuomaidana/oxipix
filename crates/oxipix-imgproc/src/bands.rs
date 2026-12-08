//! Row bands for kernels that finish in tens of microseconds.

mod simd;

pub(crate) use simd::{OutBuf, filled};

/// Output elements from which the default bands of [`crate::rows`] (four per thread, which balances uneven
/// cores) are used. Sub-millisecond kernels below 16 MiB get one band per thread so rayon scheduling does
/// not split them too finely.
#[cfg(any(test, all(feature = "parallel", not(target_vendor = "apple"))))]
const FINE_FROM: usize = 1 << 24;

/// Output elements below which a kernel stays on the calling thread on macOS, whatever the kernel asks for.
#[cfg(all(target_os = "macos", any(test, feature = "parallel")))]
const MACOS_MIN: usize = 1 << 18;

/// The threshold in effect: the kernel's own, raised to [`MACOS_MIN`] on macOS.
#[cfg(all(target_os = "macos", any(test, feature = "parallel")))]
fn effective(threshold: usize) -> usize {
    threshold.max(MACOS_MIN)
}

/// The threshold in effect: the kernel's own (macOS raises it).
#[cfg(all(not(target_os = "macos"), any(test, feature = "parallel")))]
fn effective(threshold: usize) -> usize {
    threshold
}

/// Calls `work(first_row, band)` on bands of whole rows of `out`, one band per thread below [`FINE_FROM`]
/// elements and four per thread above.
///
/// On Apple targets with `parallel`, bands run on a spinning-then-parking worker pool using ~64K-byte stripes.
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
    #[cfg(all(not(feature = "parallel"), not(test)))]
    {
        let _ = (threshold, row_len);
        work(0, out)
    }
    #[cfg(all(feature = "parallel", not(test)))]
    {
        let threshold = effective(threshold);
        if row_len == 0 || out.len() < threshold {
            return work(0, out);
        }
        #[cfg(target_vendor = "apple")]
        {
            dispatch_bands(out, row_len, work)
        }
        #[cfg(not(target_vendor = "apple"))]
        {
            run_parallel_bands(threshold, out, row_len, work)
        }
    }
    #[cfg(test)]
    {
        let _ = effective(threshold);
        run_parallel_bands(threshold, out, row_len, work)
    }
}

/// Runs `work` over whole-row bands on the rayon pool.
#[cfg(any(test, all(feature = "parallel", not(target_vendor = "apple"))))]
#[inline(always)]
fn run_parallel_bands<'a, F>(
    threshold: usize,
    out: OutBuf<'a>,
    row_len: usize,
    work: F,
) -> &'a mut [u8]
where
    F: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let threads =
        *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from));
    let per_band = rows_per_band(out.len(), out.len() / row_len.max(1), threads);
    // Rows of `per_band` rows each, so that the bands of the shared splitting are whole numbers of them.
    simd::run_rows(out, threshold, row_len * per_band, |first, band| {
        work(first * per_band, band)
    })
}

/// Rows in each band of an output of `len` elements and `rows` rows for `threads` threads.
#[cfg(any(test, all(feature = "parallel", not(target_vendor = "apple"))))]
#[inline(always)]
fn rows_per_band(len: usize, rows: usize, threads: usize) -> usize {
    if len >= FINE_FROM {
        1
    } else {
        rows.div_ceil(threads).max(1)
    }
}

/// Rows per stripe for ~64K-byte work-stealing chunks (at most 128 stripes).
#[cfg(all(feature = "parallel", target_vendor = "apple"))]
fn stripe_rows(len: usize, row_len: usize) -> usize {
    (len / row_len)
        .div_ceil((len / (1 << 16)).clamp(1, 128))
        .max(1)
}

/// Runs the bands of `out` on the Apple spinning-then-parking pool.
#[cfg(all(feature = "parallel", target_vendor = "apple"))]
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
    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    use std::sync::{
        Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    };

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    static TEST_SERIAL: Mutex<()> = Mutex::new(());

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
    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    fn stamp<const N: usize>(first: usize, band: OutBuf<'_>) -> &mut [u8] {
        band.write_rows(N, |k, row| {
            let v = ((first + k) % 251) as u8 + 1;
            row.fill_chunks::<1>(|_, d| d[0] = v)
        })
    }

    /// What [`stamp`] leaves in `rows` rows of `N` bytes.
    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    fn stamped<const N: usize>(rows: usize) -> Vec<u8> {
        (0..rows).flat_map(|r| [(r % 251) as u8 + 1; N]).collect()
    }

    /// Dispatches `256 * 1024` bytes while recording whether a worker thread ran any band.
    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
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

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn pool_claims_every_band_once() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        run_parallel_stamp_checked();
    }

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    fn panic_in_second_band() {
        let _ = filled(256 * 1024, |buf| {
            dispatch_bands(buf, 64, |first, band| {
                assert!(first == 0, "band failed");
                stamp::<64>(first, band)
            })
        });
    }

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    #[test]
    #[should_panic(expected = "band failed")]
    fn a_panic_in_a_dispatched_band_reaches_the_caller() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        panic_in_second_band();
    }

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn pool_recovers_after_panic_and_keeps_using_workers() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let panicked = std::panic::catch_unwind(panic_in_second_band);
        assert!(panicked.is_err());
        run_parallel_stamp_checked();
    }

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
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

    #[cfg(all(feature = "parallel", target_vendor = "apple"))]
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
