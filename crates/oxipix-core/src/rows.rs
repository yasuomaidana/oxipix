//! Row-level building blocks shared by the filters: replicated borders, weighted sums of shifted slices and
//! the row bands that the `parallel` feature runs on the rayon pool.

use std::ops::Range;

/// `acc[i] += weight * src[i]` for every element of `acc`; `src` may be longer.
///
/// Written as a plain zip over slices so it compiles to widening multiply-accumulate on vectors.
#[inline]
pub fn accumulate<T: Copy + Into<u16>>(acc: &mut [u16], src: &[T], weight: u16) {
    acc.iter_mut()
        .zip(src)
        .for_each(|(a, s)| *a = a.wrapping_add(weight * (*s).into()));
}

/// `row` with its first and last pixel repeated `pixels` times on each side (`channels` bytes per pixel).
pub fn pad_row<T: Copy>(row: &[T], channels: usize, pixels: usize, out: &mut Vec<T>) {
    out.clear();
    for _ in 0..pixels {
        out.extend_from_slice(&row[..channels]);
    }
    out.extend_from_slice(row);
    for _ in 0..pixels {
        out.extend_from_slice(&row[row.len() - channels..]);
    }
}

/// Output elements below which a kernel runs on the calling thread: threads cost more than they save on small
/// pictures. About a quarter of a megapixel of one channel.
pub const PARALLEL_MIN_ELEMENTS: usize = 1 << 18;

/// Calls `work(first_row, band)` on bands of whole rows of `out` (`row_len` elements per row).
///
/// With the `parallel` feature and at least [`PARALLEL_MIN_ELEMENTS`] elements the bands run on the rayon pool
/// (the caller's pool, so `ThreadPoolBuilder::install` sets the thread count); otherwise `work` gets every
/// row at once. Each output row must depend only on shared input, so both paths give identical results.
#[inline(always)]
pub fn for_each_band<T, F>(out: &mut [T], row_len: usize, work: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    for_each_band_from(PARALLEL_MIN_ELEMENTS, out, row_len, work);
}

/// Rows in each band of [`for_each_fine_band`].
#[cfg(any(test, feature = "parallel"))]
const FINE_ROWS: usize = 8;

/// [`for_each_band`] with bands of a few rows instead of four per thread, for kernels whose rows differ in cost
/// or whose cores differ in speed: free threads take the bands that are left, so no thread is left alone with a
/// long one at the end. The calling thread takes bands too. A thread of a rayon pool leaves the bands to rayon's
/// splitting instead with 1 MiB or more to fill, or when it is the only thread of its pool.
#[inline(always)]
pub fn for_each_fine_band<T, F>(out: &mut [T], row_len: usize, work: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    #[cfg(any(test, feature = "test-hooks"))]
    let min = FORCED_MIN.get().unwrap_or(PARALLEL_MIN_ELEMENTS);
    #[cfg(not(any(test, feature = "test-hooks")))]
    let min = PARALLEL_MIN_ELEMENTS;
    #[cfg(feature = "parallel")]
    {
        if row_len > 0 && out.len() >= min {
            let fine = |band: usize, rows: &mut [T]| work(band * FINE_ROWS, rows);
            if takes_fine_bands(size_of_val(out)) {
                take_fine_bands(out, FINE_ROWS * row_len, &fine);
            } else {
                share_bands(out, FINE_ROWS * row_len, &fine);
            }
            return;
        }
    }
    let _ = (min, row_len);
    work(0, out);
}

/// Bands per thread of [`for_each_shared_band`].
#[cfg(feature = "parallel")]
const SHARED_BANDS_PER_THREAD: usize = 8;

/// [`for_each_band_from`] for kernels that finish in tens or hundreds of microseconds, where a pool that has to be
/// woken costs a good part of the call. The rows go out in about eight bands per thread and the calling thread takes
/// bands too, so the threads that wake late, or run on slower cores, leave little work to wait for. A band is a
/// few rows, so `work` must not have a set-up that costs as much as a row.
#[inline(always)]
pub fn for_each_shared_band<T, F>(min_elements: usize, out: &mut [T], row_len: usize, work: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    banded(min_elements, out, row_len, work, true);
}

/// [`for_each_shared_band`] in which a thread of the pool takes bands itself as well, like any other caller,
/// instead of splitting them as a parallel iterator does.
#[inline(always)]
pub fn for_each_taken_band<T: Send>(
    min_elements: usize,
    out: &mut [T],
    row_len: usize,
    work: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    banded(min_elements, out, row_len, work, false);
}

#[inline(always)]
fn banded<T, F>(min_elements: usize, out: &mut [T], row_len: usize, work: F, split_on_pool: bool)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    #[cfg(any(test, feature = "test-hooks"))]
    let min = FORCED_MIN.get().unwrap_or(min_elements);
    #[cfg(not(any(test, feature = "test-hooks")))]
    let min = min_elements;
    #[cfg(feature = "parallel")]
    {
        if row_len > 0 && out.len() >= min {
            let per_band = (out.len() / row_len)
                .div_ceil(rayon::current_num_threads() * SHARED_BANDS_PER_THREAD)
                .max(1);
            let share = if split_on_pool {
                share_bands
            } else {
                take_bands
            };
            share(out, per_band * row_len, &|band, rows| {
                work(band * per_band, rows)
            });
            return;
        }
    }
    let _ = (min, row_len, split_on_pool);
    work(0, out);
}

/// Whether the calling thread belongs to a rayon pool, whose size then bounds how far its work spreads. Always
/// false without the `parallel` feature.
#[must_use]
pub fn on_pool_thread() -> bool {
    #[cfg(feature = "parallel")]
    return rayon::current_thread_index().is_some();
    #[cfg(not(feature = "parallel"))]
    false
}

/// Whether the calling thread belongs to a rayon pool of one thread: its caller asked for one thread, so a
/// scheduler of its own has to stay off other threads. Always false without the `parallel` feature.
#[must_use]
pub fn on_single_thread_pool() -> bool {
    #[cfg(feature = "parallel")]
    {
        on_pool_thread() && rayon::current_num_threads() == 1
    }
    #[cfg(not(feature = "parallel"))]
    {
        false
    }
}

/// Bytes of output from which a thread of a rayon pool leaves the bands of [`for_each_fine_band`] to rayon's
/// splitting, which gives each thread a long run of neighbouring rows. Below it the call is over before a split
/// has gone round sleeping threads. On hosted runners, from inside a pool, at 451x300 RGBA (0.5 MB) taking the
/// bands took 6 percent less time for `warp_affine` and 3 to 4 percent less for `remap` on Linux x86_64 (EPYC 7763)
/// and arm64 (Neoverse-N2), and about a quarter less for `warp_affine` and `warp_perspective` on macOS. At 640x480
/// RGBA (1.2 MB) x86_64 and Neoverse-V3 still gained 2 to 6 percent but Neoverse-N2 lost about 5, and at 1920x1080
/// RGBA (8 MB) the two ways were within 3 percent.
#[cfg(feature = "parallel")]
const FINE_SPLIT_BYTES: usize = 1 << 20;

/// Whether [`for_each_fine_band`] goes through [`take_fine_bands`] for `bytes` of output. All that saves is the wait
/// for threads that sleep, and a pool of one thread has no other: its bands go through [`share_bands`] at any size.
#[cfg(feature = "parallel")]
#[inline(always)]
fn takes_fine_bands(bytes: usize) -> bool {
    bytes < FINE_SPLIT_BYTES && rayon::current_num_threads() > 1
}

/// [`take_bands`] for [`for_each_fine_band`]. A thread of the pool that ends a band once every band has been taken
/// then ends the helper tasks that no other thread has claimed, which after a small picture is often all of them,
/// as the pool has not woken yet: [`take_bands`] would spin for them first. The other callers of [`take_bands`]
/// do not come through here.
#[cfg(feature = "parallel")]
fn take_fine_bands<T: Send>(
    out: &mut [T],
    band_len: usize,
    work: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    let Some(caller) = rayon::current_thread_index() else {
        return take_bands(out, band_len, work);
    };
    let bands = out.len().div_ceil(band_len);
    let begun = std::sync::atomic::AtomicUsize::new(0);
    take_bands(out, band_len, &|band, rows| {
        begun.fetch_add(1, AcqRel);
        work(band, rows);
        if begun.load(Acquire) == bands && rayon::current_thread_index() == Some(caller) {
            end_local_tasks(rayon::current_num_threads() - 1);
        }
    });
}

/// Runs at most `most` of the tasks the calling thread of a rayon pool has started and no other thread has claimed.
#[cfg(feature = "parallel")]
fn end_local_tasks(most: usize) -> usize {
    (0..most)
        .take_while(|_| matches!(rayon::yield_local(), Some(rayon::Yield::Executed)))
        .count()
}

/// Calls `work(index, band)` on every `band_len` elements of `out`, on the rayon pool with the calling thread taking
/// part. A thread of the pool splits the bands as any parallel iterator does. Any other thread would sleep until
/// the pool woke and finished, so it takes bands itself, starting at once, alongside one task per other thread.
#[cfg(feature = "parallel")]
fn share_bands<T: Send>(out: &mut [T], band_len: usize, work: &(dyn Fn(usize, &mut [T]) + Sync)) {
    if on_pool_thread() {
        use rayon::prelude::*;
        out.par_chunks_mut(band_len)
            .enumerate()
            .for_each(|(band, rows)| work(band, rows));
        return;
    }
    take_bands(out, band_len, work);
}

/// The calling thread takes bands, starting at once, alongside one task per other thread.
#[cfg(feature = "parallel")]
fn take_bands<T: Send>(out: &mut [T], band_len: usize, work: &(dyn Fn(usize, &mut [T]) + Sync)) {
    let bands = std::sync::Mutex::new(out.chunks_mut(band_len).enumerate());
    let drain = || {
        // The lock is held only to take a band, never while `work` runs.
        let next = || loop {
            match bands.try_lock() {
                Ok(mut bands) => break bands.next(),
                Err(std::sync::TryLockError::Poisoned(bands)) => break bands.into_inner().next(),
                Err(std::sync::TryLockError::WouldBlock) => std::hint::spin_loop(),
            }
        };
        while let Some((band, rows)) = next() {
            work(band, rows);
        }
    };
    let left = std::sync::atomic::AtomicUsize::new(rayon::current_num_threads() - 1);
    rayon::in_place_scope(|scope| {
        for _ in 1..rayon::current_num_threads() {
            scope.spawn(|_| {
                drain();
                left.fetch_sub(1, std::sync::atomic::Ordering::Release);
            });
        }
        drain();
        // Sleeping on the scope and being woken costs more than the last helpers usually still need.
        let begin = std::time::Instant::now();
        while left.load(std::sync::atomic::Ordering::Acquire) != 0
            && begin.elapsed().as_micros() < 50
        {
            std::hint::spin_loop();
        }
    });
}

/// [`for_each_band`] with a threshold of `min_elements` instead of [`PARALLEL_MIN_ELEMENTS`], for kernels
/// that are cheap enough per element that the shared threshold is too high. Tests still override it.
#[inline(always)]
pub fn for_each_band_from<T, F>(min_elements: usize, out: &mut [T], row_len: usize, work: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    #[cfg(any(test, feature = "test-hooks"))]
    let min = FORCED_MIN.get().unwrap_or(min_elements);
    #[cfg(not(any(test, feature = "test-hooks")))]
    let min = min_elements;
    for_each_band_with(min, out, row_len, work);
}

#[cfg(any(test, feature = "test-hooks"))]
thread_local! {
    /// Test-only override of the threshold for the calling thread.
    static FORCED_MIN: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the parallel threshold set to `min` elements on this thread (tests only).
#[cfg(any(test, feature = "test-hooks"))]
pub fn with_min_elements<R>(min: usize, f: impl FnOnce() -> R) -> R {
    FORCED_MIN.set(Some(min));
    let result = f();
    FORCED_MIN.set(None);
    result
}

/// [`for_each_band`] with an explicit threshold, so tests can force the parallel path on small data.
#[inline(always)]
pub fn for_each_band_with<T, F>(min_elements: usize, out: &mut [T], row_len: usize, work: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        // A pool of one thread only adds the time it takes to wake it.
        if row_len > 0 && out.len() >= min_elements && rayon::current_num_threads() > 1 {
            let per_band = (out.len() / row_len)
                .div_ceil(rayon::current_num_threads() * 4)
                .max(1);
            out.par_chunks_mut(per_band * row_len)
                .enumerate()
                .for_each(|(band, rows)| work(band * per_band, rows));
            return;
        }
    }
    let _ = (min_elements, row_len);
    work(0, out);
}

/// Calls `work` on bands of consecutive rows that together cover `rows`, and returns the results in row order.
///
/// For kernels whose output length is not known in advance (point lists). With the `parallel` feature and at
/// least [`PARALLEL_MIN_ELEMENTS`] elements (`rows.len() * row_len`) the bands run on the rayon pool; otherwise, and on
/// a pool of one thread, `work` gets every row at once.
pub fn map_row_bands<R, F>(rows: Range<usize>, row_len: usize, work: F) -> Vec<R>
where
    R: Send,
    F: Fn(Range<usize>) -> R + Sync,
{
    #[cfg(any(test, feature = "test-hooks"))]
    let min = FORCED_MIN.get().unwrap_or(PARALLEL_MIN_ELEMENTS);
    #[cfg(not(any(test, feature = "test-hooks")))]
    let min = PARALLEL_MIN_ELEMENTS;
    #[cfg(feature = "parallel")]
    {
        use rayon::prelude::*;
        let large = !rows.is_empty() && rows.len() * row_len >= min;
        if large && rayon::current_num_threads() > 1 {
            let per_band = rows.len().div_ceil(rayon::current_num_threads() * 4);
            return (0..rows.len().div_ceil(per_band))
                .into_par_iter()
                .map(|band| {
                    let first = rows.start + band * per_band;
                    work(first..(first + per_band).min(rows.end))
                })
                .collect();
        }
    }
    let _ = (min, row_len);
    vec![work(rows)]
}

/// Index of row `y + dy` clamped to `0..height`.
#[inline]
pub fn clamp_row(y: usize, dy: isize, height: usize) -> usize {
    y.saturating_add_signed(dy).min(height - 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[test]
    fn accumulate_adds_the_weighted_source() {
        let mut acc = [1u16, 2, 3];
        accumulate(&mut acc, &[10u8, 20, 30, 99], 2);
        assert_eq!(acc, [21, 42, 63]);
        accumulate(&mut acc, &[1u16, 1, 1], 3);
        assert_eq!(acc, [24, 45, 66]);
    }

    #[rstest]
    #[case(1, 2, &[1, 2, 3], &[1, 1, 1, 2, 3, 3, 3])]
    #[case(3, 1, &[1, 2, 3, 4, 5, 6], &[1, 2, 3, 1, 2, 3, 4, 5, 6, 4, 5, 6])]
    #[case(1, 0, &[7, 8], &[7, 8])]
    fn borders_repeat_the_edge_pixels(
        #[case] channels: usize,
        #[case] pixels: usize,
        #[case] row: &[u8],
        #[case] want: &[u8],
    ) {
        let mut out = vec![9];
        pad_row(row, channels, pixels, &mut out);
        assert_eq!(out, want);
    }

    /// Fills every element with its row number, so the bands' first rows can be checked.
    fn rows_of(min: usize, rows: usize, row_len: usize) -> Vec<usize> {
        let mut out = vec![usize::MAX; rows * row_len];
        for_each_band_with(min, &mut out, row_len, |first, band| {
            for (k, row) in band.chunks_exact_mut(row_len).enumerate() {
                row.fill(first + k);
            }
        });
        out
    }

    #[rstest]
    #[case(usize::MAX, 37, 5)]
    #[case(0, 37, 5)]
    #[case(0, 1, 1)]
    #[case(0, 0, 4)]
    fn every_row_is_visited_once_with_its_own_number(
        #[case] min: usize,
        #[case] rows: usize,
        #[case] row_len: usize,
    ) {
        let out = rows_of(min, rows, row_len);
        assert!(
            out.chunks(row_len)
                .enumerate()
                .all(|(y, row)| row.iter().all(|v| *v == y))
        );
        assert_eq!(out.len(), rows * row_len);
    }

    #[rstest]
    #[case(usize::MAX, 37)]
    #[case(0, 37)]
    #[case(0, 8)]
    #[case(0, 0)]
    fn fine_bands_visit_every_row_once(#[case] min: usize, #[case] rows: usize) {
        let mut out = vec![usize::MAX; rows * 3];
        with_min_elements(min, || {
            for_each_fine_band(&mut out, 3, |first, band| {
                assert!(min != 0 || band.len() <= FINE_ROWS * 3 || !cfg!(feature = "parallel"));
                for (k, row) in band.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    row.fill(first + k);
                }
            });
        });
        assert!(
            out.chunks(3)
                .enumerate()
                .all(|(y, row)| row.iter().all(|v| *v == y))
        );
    }

    /// A thread of a pool takes the fine bands of a small picture as the test above does from outside one, and
    /// leaves the shared bands to rayon.
    #[cfg(feature = "parallel")]
    #[test]
    fn fine_bands_visit_every_row_once_from_a_pool_thread() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("a pool of two threads");
        pool.install(|| {
            assert!(on_pool_thread());
            fine_bands_visit_every_row_once(0, 37);
            shared_bands_visit_every_row_once(0, 37);
        });
    }

    /// A pool thread takes bands itself here; a pool of one thread leaves it all of them.
    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(1)]
    #[case(3)]
    fn taken_bands_visit_every_row_once_from_a_pool_thread(#[case] threads: usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool builds");
        let mut out = vec![usize::MAX; 111];
        pool.install(|| {
            for_each_taken_band(0, &mut out, 3, &|first, band| {
                for (k, row) in band.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    row.fill(first + k);
                }
            });
        });
        assert!(
            out.chunks(3)
                .enumerate()
                .all(|(y, row)| row.iter().all(|v| *v == y))
        );
    }

    /// One of the functions that hand out the bands.
    #[cfg(feature = "parallel")]
    type Sharer = fn(&mut [usize], usize, &(dyn Fn(usize, &mut [usize]) + Sync));

    /// `rows` rows of 4 filled through `share` in bands of 2 rows: every element gets its row number.
    #[cfg(feature = "parallel")]
    fn rows_through(share: Sharer, rows: usize) -> Vec<usize> {
        let mut out = vec![usize::MAX; rows * 4];
        share(&mut out, 8, &|band, part| {
            for (k, row) in part.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                row.fill(band * 2 + k);
            }
        });
        out
    }

    /// [`rows_through`] the bands a caller takes or those it shares.
    #[cfg(feature = "parallel")]
    fn banded_rows(taken: bool, rows: usize) -> Vec<usize> {
        rows_through(if taken { take_bands } else { share_bands }, rows)
    }

    /// The rows [`banded_rows`] has to give.
    #[cfg(feature = "parallel")]
    fn numbered_rows(rows: usize) -> Vec<usize> {
        (0..rows).flat_map(|y| [y; 4]).collect()
    }

    #[cfg(feature = "parallel")]
    fn pool_of(threads: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a rayon pool")
    }

    /// A thread of a pool fills every band once whether it takes the bands itself or leaves them to rayon, and so
    /// does a thread outside.
    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(1, true)]
    #[case(1, false)]
    #[case(2, true)]
    #[case(2, false)]
    #[case(4, true)]
    fn a_pool_thread_fills_every_band_once_either_way(#[case] threads: usize, #[case] taken: bool) {
        let pool = pool_of(threads);
        assert_eq!(pool.install(|| banded_rows(taken, 37)), numbered_rows(37));
        assert_eq!(pool.install(|| banded_rows(taken, 0)), numbered_rows(0));
        assert_eq!(banded_rows(taken, 37), numbered_rows(37));
    }

    /// A band that shares bands of its own, each call taken or left to rayon.
    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(1, true, true)]
    #[case(2, true, true)]
    #[case(2, true, false)]
    #[case(2, false, true)]
    #[case(3, false, false)]
    fn nested_calls_fill_every_band_once(
        #[case] threads: usize,
        #[case] outer_taken: bool,
        #[case] inner_taken: bool,
    ) {
        let mut out = vec![usize::MAX; 9 * 4];
        let share = if outer_taken { take_bands } else { share_bands };
        pool_of(threads).install(|| {
            share(&mut out, 8, &|band, part| {
                for (k, row) in part.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let rows = band * 2 + k + 20;
                    assert_eq!(banded_rows(inner_taken, rows), numbered_rows(rows));
                    row.fill(band * 2 + k);
                }
            });
        });
        assert_eq!(out, numbered_rows(9));
    }

    /// A pool of one thread has nobody to claim the tasks its thread starts: it ends them itself, up to the number
    /// asked for, and a thread outside a pool has none.
    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(3, 0, 0)]
    #[case(3, 2, 2)]
    #[case(3, 3, 3)]
    #[case(3, 5, 3)]
    fn a_pool_thread_ends_the_tasks_nobody_claimed(
        #[case] tasks: usize,
        #[case] most: usize,
        #[case] ended: usize,
    ) {
        let done = std::sync::atomic::AtomicUsize::new(0);
        let count = pool_of(1).install(|| {
            rayon::in_place_scope(|scope| {
                for _ in 0..tasks {
                    scope.spawn(|_| {
                        done.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    });
                }
                let count = end_local_tasks(most);
                assert_eq!(done.load(std::sync::atomic::Ordering::SeqCst), ended);
                count
            })
        });
        assert_eq!(count, ended);
        assert_eq!(done.into_inner(), tasks);
        assert_eq!(end_local_tasks(most), 0);
    }

    /// The fine bands of a small picture from a pool of one thread and of several: every row once, whoever ends the
    /// helper tasks.
    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(1)]
    #[case(2)]
    #[case(4)]
    fn taken_fine_bands_fill_every_band_once(#[case] threads: usize) {
        let fill = |rows: usize| rows_through(take_fine_bands, rows);
        let pool = pool_of(threads);
        assert_eq!(pool.install(|| fill(37)), numbered_rows(37));
        assert_eq!(pool.install(|| fill(0)), numbered_rows(0));
        assert_eq!(fill(37), numbered_rows(37));
    }

    /// The limit of the fine bands, through the public functions: the last row count below [`FINE_SPLIT_BYTES`], then
    /// the first at it. Only below it, and only with another thread in the pool, are the fine bands taken. The shared
    /// bands of a pool thread are rayon's at any size.
    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(1, 1, false)]
    #[case(1, 0, false)]
    #[case(2, 1, true)]
    #[case(2, 0, false)]
    #[case(4, 1, true)]
    fn bands_of_a_pool_thread_are_whole_around_the_limit(
        #[case] threads: usize,
        #[case] fewer: usize,
        #[case] taken: bool,
    ) {
        let rows = FINE_SPLIT_BYTES / size_of::<[usize; 3]>() + 1 - fewer;
        pool_of(threads).install(|| {
            assert_eq!(takes_fine_bands(rows * size_of::<[usize; 3]>()), taken);
            fine_bands_visit_every_row_once(0, rows);
            shared_bands_visit_every_row_once(0, rows);
        });
    }

    /// The first row of every band [`for_each_shared_band`] hands out for `rows` rows of 3, after checking that the
    /// bands cover the rows once each, in whole rows.
    fn shared_band_starts(min: usize, rows: usize) -> Vec<usize> {
        let starts = std::sync::Mutex::new(Vec::new());
        let mut out = vec![usize::MAX; rows * 3];
        with_min_elements(min, || {
            for_each_shared_band(usize::MAX, &mut out, 3, |first, band| {
                starts.lock().expect("no band panics").push(first);
                for (k, row) in band.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    row.fill(first + k);
                }
            });
        });
        assert!(
            out.chunks(3)
                .enumerate()
                .all(|(y, row)| row.iter().all(|v| *v == y))
        );
        let mut starts = starts.into_inner().expect("no band panics");
        starts.sort_unstable();
        starts
    }

    #[rstest]
    #[case(usize::MAX, 37)]
    #[case(0, 37)]
    #[case(0, 1)]
    #[case(0, 0)]
    fn shared_bands_visit_every_row_once(#[case] min: usize, #[case] rows: usize) {
        shared_band_starts(min, rows);
    }

    /// Eight bands per thread, so that the threads that are late or slow leave little to the others.
    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(64, 16, 4)]
    #[case(65, 13, 5)]
    #[case(5, 5, 1)]
    fn shared_bands_are_eight_per_thread(
        #[case] rows: usize,
        #[case] bands: usize,
        #[case] per_band: usize,
    ) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .expect("a pool of two threads");
        let starts = pool.install(|| shared_band_starts(0, rows));
        assert_eq!(starts, (0..bands).map(|b| b * per_band).collect::<Vec<_>>());
    }

    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(1, true)]
    #[case(2, false)]
    fn only_a_pool_of_one_thread_is_single(#[case] threads: usize, #[case] single: bool) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a rayon pool");
        assert_eq!(pool.install(on_single_thread_pool), single);
        assert!(!on_single_thread_pool());
    }

    #[test]
    fn a_test_thread_is_on_no_pool() {
        assert!(!on_pool_thread());
        assert!(!on_single_thread_pool());
    }

    #[test]
    fn a_zero_row_length_still_calls_the_work_once() {
        let mut empty: Vec<u8> = Vec::new();
        let calls = std::sync::atomic::AtomicUsize::new(0);
        for_each_band_with(0, &mut empty, 0, |_, _| {
            calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        });
        assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
        let mut big = vec![0u8; 8];
        for_each_band(&mut big, 4, |first, band| band.fill(first as u8 + 1));
        assert_eq!(big, [1; 8]);
    }

    #[rstest]
    #[case(usize::MAX, 3..40)]
    #[case(0, 3..40)]
    #[case(0, 5..6)]
    #[case(0, 4..4)]
    fn mapped_bands_cover_the_rows_in_order(#[case] min: usize, #[case] rows: Range<usize>) {
        let bands = with_min_elements(min, || {
            map_row_bands(rows.clone(), 5, Iterator::collect::<Vec<_>>)
        });
        assert_eq!(bands.concat(), rows.collect::<Vec<_>>());
    }

    /// Several bands on one thread only add the work of joining their results.
    #[cfg(feature = "parallel")]
    #[rstest]
    #[case(1, 1)]
    #[case(2, 8)]
    fn mapped_bands_are_four_per_thread_and_one_on_a_single_thread(
        #[case] threads: usize,
        #[case] bands: usize,
    ) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a small pool");
        let got = pool.install(|| with_min_elements(0, || map_row_bands(0..64, 5, |rows| rows)));
        assert_eq!(got.len(), bands);
    }

    #[rstest]
    #[case(0, -2, 5, 0)]
    #[case(4, 3, 5, 4)]
    #[case(2, 1, 5, 3)]
    #[case(2, -1, 5, 1)]
    fn rows_clamp_to_the_picture(
        #[case] y: usize,
        #[case] dy: isize,
        #[case] height: usize,
        #[case] want: usize,
    ) {
        assert_eq!(clamp_row(y, dy, height), want);
    }
}
