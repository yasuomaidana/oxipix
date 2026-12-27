//! A chosen number of bands, with the calling thread taking part.

use super::{OutBuf, check_slice, run_rows};
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

/// How long the calling thread waits, spinning, for the bands that other threads are still in when none is left
/// to take: sleeping on the scope and being woken costs more than these bands usually still need. The bound is
/// for the band that never ends (its thread lost the processor, or `work` panicked).
const LAST_BANDS_MICROS: u128 = 200;

impl<'a> OutBuf<'a> {
    /// Calls `work(first_row, band)` on at most `bands` bands of whole `row_len`-byte rows, on the rayon pool with
    /// the calling thread taking part, when the buffer has at least `threshold` bytes. A thread that wakes late
    /// leaves its band to the others.
    pub(crate) fn spread(
        self,
        threshold: usize,
        row_len: usize,
        bands: usize,
        work: &(dyn for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync),
    ) -> &'a mut [u8] {
        // The shared bands never split a row, so a row of `per_band` rows is a band. They put two of these long rows
        // in one only past eight bands per thread, so `bands` is held to that.
        let bands = bands.clamp(1, rayon::current_num_threads() * 8);
        let per_band = (self.len() / row_len.max(1)).div_ceil(bands).max(1);
        run_rows(self, threshold, per_band * row_len, &|first, band| {
            work(first * per_band, band)
        })
    }

    /// Calls `work(first_row, band)` on bands of `band_rows` rows of `row_len` bytes (neither is zero), on the
    /// rayon pool. Every thread of the pool, the calling one included, takes the next band that is left until none
    /// is. A thread that is slow or late then holds one band and no more; the tasks a parallel iterator splits
    /// off hold several, which the other threads cannot take back, and are handed over one thread after another
    /// (measured on a 3-processor Apple runner: 1.25 to 1.9 times OpenCV's time, against 0.9 to 1.0 this way).
    #[cfg_attr(not(target_vendor = "apple"), allow(dead_code))]
    pub(crate) fn claimed(
        self,
        row_len: usize,
        band_rows: usize,
        work: &(dyn for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync),
    ) -> &'a mut [u8] {
        let (stride, len) = (band_rows * row_len, self.len());
        let bands = len.div_ceil(stride);
        let base = AtomicPtr::new(self.0.as_mut_ptr());
        // A counter and no lock: a thread that loses the processor while it holds a lock puts the others to sleep,
        // and with bands this short that happened often enough to cost more than the bands.
        let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let drain = || {
            loop {
                let band = next.fetch_add(1, Ordering::Relaxed);
                if band >= bands {
                    break;
                }
                let start = band * stride;
                // SAFETY: `band < bands`, so the range starts inside the buffer and is cut at its end; the counter
                // gives every band to one thread, so the ranges are disjoint, and the buffer is borrowed
                // exclusively by `self` until the scope below has ended.
                let rows = unsafe {
                    let first = base.load(Ordering::Relaxed).add(start);
                    std::slice::from_raw_parts_mut(first, stride.min(len - start))
                };
                check_slice(rows, |buf| work(band * band_rows, buf));
                done.fetch_add(1, Ordering::Release);
            }
        };
        rayon::in_place_scope(|scope| {
            for _ in 1..rayon::current_num_threads() {
                scope.spawn(|_| drain());
            }
            drain();
            // A task that no thread has started yet is run by this thread when the scope ends, and finds no band.
            let begin = std::time::Instant::now();
            while done.load(Ordering::Acquire) != bands
                && begin.elapsed().as_micros() < LAST_BANDS_MICROS
            {
                std::hint::spin_loop();
            }
        });
        // SAFETY: the bands are the chunks of the whole buffer and each was taken once. The scope has ended, so
        // every task has returned and no band is left (a task ends when the counter passes the last band, and a
        // panic in `work` leaves the scope by unwinding); `check_slice` verified that `work` returned each band
        // whole and initialised.
        unsafe { self.assume_init() }
    }
}

#[cfg(test)]
mod tests {
    use crate::bands::{OutBuf, filled};
    use rstest::rstest;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Writes its number into every byte of every row of the band.
    fn number_rows<const N: usize>(first: usize, band: OutBuf<'_>) -> &mut [u8] {
        band.write_rows(N, |k, row| {
            row.fill_chunks::<1>(|_, d| d[0] = (first + k) as u8)
        })
    }

    /// The rows of [`number_rows`]: `rows` rows of `N` bytes.
    fn numbered<const N: usize>(rows: usize) -> Vec<u8> {
        (0..rows).flat_map(|r| [r as u8; N]).collect()
    }

    #[rstest]
    #[case(1, 1, 1)]
    #[case(37, 5, 8)]
    #[case(64, 8, 8)]
    #[case(200, 1, 200)]
    #[case(9, 100, 1)]
    fn claimed_bands_cover_every_row_once(
        #[case] rows: usize,
        #[case] band_rows: usize,
        #[case] bands: usize,
    ) {
        let calls = AtomicUsize::new(0);
        let out = filled(rows * 7, |buf| {
            buf.claimed(7, band_rows, &|first, band| {
                calls.fetch_add(1, Ordering::Relaxed);
                assert!(first % band_rows == 0 && band.len() <= band_rows * 7);
                number_rows::<7>(first, band)
            })
        });
        assert_eq!(out, numbered::<7>(rows));
        assert_eq!(calls.into_inner(), bands);
    }

    #[rstest]
    #[case(1)]
    #[case(2)]
    #[case(5)]
    fn claimed_bands_do_not_depend_on_the_pool(#[case] threads: usize) {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool");
        let out = pool.install(|| filled(4096 * 16, |buf| buf.claimed(16, 3, &number_rows::<16>)));
        assert_eq!(out, numbered::<16>(4096));
    }

    #[test]
    #[should_panic(expected = "band failed")]
    fn a_panic_in_a_claimed_band_reaches_the_caller() {
        let _ = filled(64 * 8, |buf| {
            buf.claimed(8, 4, &|first, band| {
                assert!(first != 8, "band failed");
                number_rows::<8>(first, band)
            })
        });
    }
}
