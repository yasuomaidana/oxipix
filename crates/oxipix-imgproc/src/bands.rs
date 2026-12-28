//! Row bands for kernels that finish in tens of microseconds.

mod lines;
mod simd;

pub(crate) use lines::Lines;
pub(crate) use simd::{
    OutBuf, RowWork, extend_filled, filled, filled_cells, fine_bands, for_each_band_in_place,
};

/// Calls `work(first_row, band)` on bands of whole rows of `row_cells` 32-bit cells: on Apple targets with
/// `apple-pool` and `parallel` on the threads of [`for_each_band_within_limit`], elsewhere on the rayon pool of
/// [`crate::rows`].
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
pub(crate) use simd::for_each_cell_band;

/// Calls `work(first_row, band)` on bands of whole rows of `row_cells` 32-bit cells on the rayon pool.
#[cfg(not(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple")))]
pub(crate) fn for_each_cell_band<F>(threshold: usize, cells: &mut [u32], row_cells: usize, work: F)
where
    F: Fn(usize, &mut [u32]) + Sync,
{
    crate::rows::for_each_band_from(threshold, cells, row_cells, work);
}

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

/// Whether [`for_each_band`] with this `threshold` runs `len` output elements on more than one band.
pub(crate) fn splits(threshold: usize, len: usize) -> bool {
    let large = len >= effective(threshold);
    let threads = pool_threads();
    cfg!(feature = "parallel") && large && threads > 1
}

/// Calls `work(first_row, band)` on bands of whole rows of `out`.
///
/// On Apple targets with `parallel` and `apple-pool` (on by default), bands run on a spinning-then-parking worker
/// pool using ~32K-byte stripes. Without `apple-pool`, or elsewhere, they are the shared bands of
/// [`crate::rows::for_each_shared_band`].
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
    split(effective(threshold), out, row_len, work, false)
}

/// [`for_each_band`] for a kernel that stays on a rayon pool of one thread: the caller asked for one thread, so the
/// Apple pool, which has its own, is left alone. There, an output of `single` elements or more is still cut into
/// bands, for a kernel whose scratch grows with them; `usize::MAX` hands over all rows at once.
///
/// Only a thread that is already in a pool asks for the number of threads: the question starts the global pool, which
/// the program may still want to set up.
#[inline(always)]
pub(crate) fn for_each_band_unless_single<'a, F>(
    threshold: usize,
    single: usize,
    out: OutBuf<'a>,
    row_len: usize,
    work: F,
) -> &'a mut [u8]
where
    F: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    #[cfg(feature = "parallel")]
    if crate::rows::on_pool_thread() && rayon::current_num_threads() == 1 {
        return simd::run_rows_on(out, effective(single), row_len, &work, false);
    }
    let _ = single;
    for_each_band(threshold, out, row_len, work)
}

/// [`for_each_band`] for a kernel that takes a few times longer than the ones the macOS floor was chosen for:
/// `threshold` holds on every platform, and the portable path makes the shared bands of
/// [`crate::rows::for_each_shared_band`]. They are cut once: splitting each of them again made 640x480
/// `add_weighted` a third slower, as the tasks became shorter than the cost of starting them.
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
    split(threshold, out, row_len, work, false)
}

/// [`for_each_band`] for the median: a pool thread takes its rows a band at a time, like any other caller, and on Apple
/// targets the threads that ran them stay awake for [`MEDIAN_LINGER`].
#[inline(always)]
pub(crate) fn for_each_taken_band<'a>(
    threshold: usize,
    out: OutBuf<'a>,
    row_len: usize,
    work: &RowWork<'_>,
) -> &'a mut [u8] {
    split(effective(threshold), out, row_len, work, true)
}

/// [`for_each_band`] for a kernel that keeps to the threads of the caller's rayon pool. The Apple pool, which has a thread
/// per core, only gets the bands of a caller outside a pool, and only when the global pool is not limited to fewer.
#[inline(always)]
pub(crate) fn for_each_band_within_limit<'a, F>(
    threshold: usize,
    out: OutBuf<'a>,
    row_len: usize,
    work: F,
) -> &'a mut [u8]
where
    F: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    // As for `fine_bands`, unit tests stay on rayon. The number of threads is only asked for a large output, because the
    // question starts the global pool.
    #[cfg(all(
        feature = "apple-pool",
        feature = "parallel",
        target_vendor = "apple",
        not(test)
    ))]
    if crate::rows::on_pool_thread()
        || out.len() >= effective(threshold) && rayon::current_num_threads() < pool_threads()
    {
        return simd::run_rows_on(out, effective(threshold), row_len, &work, false);
    }
    for_each_band(threshold, out, row_len, work)
}

/// Threads of the machine, read once.
pub(crate) fn pool_threads() -> usize {
    static THREADS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *THREADS.get_or_init(|| std::thread::available_parallelism().map_or(1, usize::from))
}

/// How long the threads that ran a median stay awake for the next one. A call every few milliseconds, such as one
/// per 2 ms, otherwise finds them asleep and waits for them to wake. The price is up to this much processor time on
/// each helper after the last call; no thread stays longer.
#[cfg(all(feature = "parallel", target_vendor = "apple"))]
// Unit tests leave the Apple pool alone (see `split`), so with `apple-pool` nothing reads this there.
#[cfg_attr(test, allow(dead_code))]
const MEDIAN_LINGER: std::time::Duration = std::time::Duration::from_millis(4);

/// The bands of [`for_each_band`] and [`for_each_short_band`].
#[inline(always)]
fn split<'a, F>(
    threshold: usize,
    out: OutBuf<'a>,
    row_len: usize,
    work: F,
    taken: bool,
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
    if row_len > 0 && out.len() >= threshold && !crate::rows::on_single_thread_pool() {
        let linger = if taken { MEDIAN_LINGER } else { simd::SPIN };
        return dispatch_bands(out, row_len, linger, work);
    }
    #[cfg(all(
        feature = "parallel",
        not(feature = "apple-pool"),
        target_vendor = "apple"
    ))]
    let linger = taken && out.len() >= threshold && !crate::rows::on_single_thread_pool();
    let done = simd::run_rows_on(out, threshold, row_len, &work, taken);
    #[cfg(all(
        feature = "parallel",
        not(feature = "apple-pool"),
        target_vendor = "apple"
    ))]
    if linger {
        crate::geometry::resize::linger::stay_awake_for(MEDIAN_LINGER);
    }
    done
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
fn dispatch_bands<'a, F>(
    out: OutBuf<'a>,
    row_len: usize,
    linger: std::time::Duration,
    work: F,
) -> &'a mut [u8]
where
    F: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    let stripe = stripe_rows(out.len(), row_len);
    simd::apply_bands(out, row_len, stripe, linger, &work)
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
    use std::time::{Duration, Instant};

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    static TEST_SERIAL: Mutex<()> = Mutex::new(());

    #[test]
    fn nothing_splits_below_the_threshold_or_without_the_feature() {
        assert!(!splits(usize::MAX, 1 << 20));
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let expected = cfg!(feature = "parallel") && threads > 1;
        assert_eq!(splits(0, 1 << 30), expected);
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
    fn in_place_bands_change_every_row_once() {
        let mut data = vec![1u8; 300];
        for_each_band_in_place(1 << 10, &mut data, 10, |first, rows| {
            for (k, row) in rows.as_chunks_mut::<10>().0.iter_mut().enumerate() {
                row.iter_mut().for_each(|v| *v += (first + k) as u8);
            }
        });
        for (y, row) in data.chunks(10).enumerate() {
            assert!(row.iter().all(|&v| v == 1 + y as u8));
        }
    }

    #[test]
    fn cell_bands_change_every_row_of_cells_once() {
        let mut cells = vec![7u32; 90];
        for_each_cell_band(1 << 6, &mut cells, 9, |first, rows| {
            assert_eq!(rows.len() % 9, 0);
            for (k, row) in rows.as_chunks_mut::<9>().0.iter_mut().enumerate() {
                row.iter_mut().for_each(|v| *v += (first + k) as u32);
            }
        });
        for (y, row) in cells.chunks(9).enumerate() {
            assert!(row.iter().all(|&v| v == 7 + y as u32));
        }
    }

    #[test]
    fn filled_cells_are_cleared_and_keep_what_is_written() {
        for min in [0, usize::MAX] {
            let cells = crate::rows::with_min_elements(min, || {
                filled_cells(90, 9, |first, rows| {
                    for (i, cell) in (first as u32 * 9..).zip(rows) {
                        assert_eq!(*cell, 0);
                        *cell = if i % 4 == 0 { i } else { 0 };
                    }
                })
            });
            let want = (0..90).map(|i| if i % 4 == 0 { i } else { 0 });
            assert!(cells.into_iter().eq(want));
        }
    }

    /// Clearing them band by band would be a second pass over memory that the system has cleared.
    #[cfg(feature = "parallel")]
    #[test]
    fn one_thread_fills_many_cells_in_one_call() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool of one thread");
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let cells = pool.install(|| {
            filled_cells(1 << 18, 1 << 9, |first, rows| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                assert!(first == 0 && rows.iter().all(|&cell| cell == 0));
                rows.fill(7);
            })
        });
        assert_eq!(calls.into_inner(), 1);
        assert_eq!(cells, vec![7; 1 << 18]);
    }

    #[test]
    fn fill_zeroed_hands_over_a_zeroed_slice_and_keeps_what_is_written() {
        let out = filled(300, |buf| {
            for_each_band(1 << 10, buf, 10, |first, band| {
                band.fill_zeroed(|rows| {
                    assert!(rows.iter().all(|&v| v == 0));
                    for (k, row) in rows.as_chunks_mut::<10>().0.iter_mut().enumerate() {
                        row[3] = (first + k) as u8 + 1;
                    }
                })
            })
        });
        for (y, row) in out.chunks(10).enumerate() {
            assert_eq!(row[3], y as u8 + 1);
            assert_eq!(row.iter().filter(|&&v| v != 0).count(), 1);
        }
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

    #[test]
    fn short_bands_keep_their_own_threshold() {
        let calls = std::sync::atomic::AtomicUsize::new(0);
        let out = filled(1 << 14, |buf| {
            for_each_short_band(1 << 10, buf, 64, |_, band| {
                calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                band.write_rows(64, |_, row| row.fill_chunks::<1>(|_, d| d[0] = 1))
            })
        });
        assert_eq!(out, vec![1; 1 << 14]);
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        assert_eq!(
            calls.into_inner() > 1,
            cfg!(feature = "parallel") && threads > 1
        );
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
    fn stamp<const N: usize>(first: usize, band: OutBuf<'_>) -> &mut [u8] {
        band.write_rows(N, |k, row| {
            let v = ((first + k) % 251) as u8 + 1;
            row.fill_chunks::<1>(|_, d| d[0] = v)
        })
    }

    /// What [`stamp`] leaves in `rows` rows of `N` bytes.
    #[cfg(feature = "parallel")]
    fn stamped<const N: usize>(rows: usize) -> Vec<u8> {
        (0..rows).flat_map(|r| [(r % 251) as u8 + 1; N]).collect()
    }

    /// The first rows of the bands of 4096 rows of 64 bytes, in a rayon pool of one thread. The output is as large as
    /// the macOS floor, so that `single` alone decides whether it is cut; no threshold is forced.
    #[cfg(feature = "parallel")]
    fn bands_in_a_pool_of_one(single: usize) -> Vec<usize> {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build();
        let firsts = std::sync::Mutex::new(Vec::new());
        let out = pool.expect("a pool").install(|| {
            let caller = std::thread::current().id();
            filled(4096 * 64, |buf| {
                for_each_band_unless_single(0, single, buf, 64, |first, band| {
                    assert_eq!(std::thread::current().id(), caller);
                    firsts.lock().expect("no panic").push(first);
                    stamp::<64>(first, band)
                })
            })
        });
        assert_eq!(out, stamped::<64>(4096));
        firsts.into_inner().expect("no panic")
    }

    #[cfg(feature = "parallel")]
    #[test]
    fn a_pool_of_one_thread_gets_all_rows_at_once_unless_asked_for_bands() {
        assert_eq!(bands_in_a_pool_of_one(usize::MAX), [0]);
        assert!(bands_in_a_pool_of_one(0).len() > 1);
    }

    /// Dispatches `256 * 1024` bytes while recording whether a worker thread ran any band.
    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    fn run_parallel_stamp_checked() {
        let caller = std::thread::current().id();
        let worker_ran = AtomicBool::new(false);
        let out = filled(256 * 1024, |buf| {
            dispatch_bands(buf, 64, simd::SPIN, |first, band| {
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
            dispatch_bands(buf, 64, simd::SPIN, |first, band| {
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

    /// A call that asks its workers to stay awake finds them awake well after the usual 300 us, and they park once the
    /// time is up; a call that does not ask leaves the usual time.
    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn workers_stay_awake_as_long_as_a_call_asks_and_then_park() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let workers = pool_threads() - 1;
        if workers == 0 {
            return;
        }
        let call = |linger: Duration| {
            let out = filled(256 * 1024, |buf| {
                dispatch_bands(buf, 64, linger, stamp::<64>)
            });
            assert_eq!(out, stamped::<64>(4096));
        };
        let all_park = || {
            let begin = Instant::now();
            while simd::sleeping_workers() != workers && begin.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(1));
            }
            simd::sleeping_workers() == workers
        };
        call(Duration::from_millis(500));
        std::thread::sleep(Duration::from_millis(50));
        assert_eq!(simd::sleeping_workers(), 0);
        assert!(all_park());
        call(simd::SPIN);
        assert!(all_park());
    }

    #[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
    #[test]
    fn nested_and_single_band_calls_run_inline() {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        let tiny = filled(64, |buf| dispatch_bands(buf, 8, simd::SPIN, stamp::<8>));
        assert_eq!(tiny, stamped::<8>(8));

        let outer = filled(256 * 1024, |buf| {
            dispatch_bands(buf, 64, simd::SPIN, |first, band| {
                let inner = filled(128, |ibuf| dispatch_bands(ibuf, 8, simd::SPIN, stamp::<8>));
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
        let _warm = filled(256 * 1024, |buf| {
            dispatch_bands(buf, 64, simd::SPIN, stamp::<64>)
        });
        std::thread::sleep(std::time::Duration::from_millis(2));

        let gate = std::sync::Barrier::new(2);
        let out = std::thread::scope(|s| {
            let contender = s.spawn(|| {
                gate.wait();
                let inner = filled(256 * 1024, |buf| {
                    dispatch_bands(buf, 64, simd::SPIN, stamp::<64>)
                });
                assert_eq!(inner, stamped::<64>(4096));
            });
            let out = filled(256 * 1024, |buf| {
                dispatch_bands(buf, 64, simd::SPIN, |first, band| {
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
