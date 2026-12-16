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
        if row_len > 0 && out.len() >= min_elements {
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

/// Calls `work(offset, chunk)` on chunks of `chunk_len` elements of `out`, for kernels that finish within some tens
/// of microseconds.
///
/// With the `parallel` feature and at least `min_elements` elements, the calling thread takes chunks alongside the
/// threads of the rayon pool instead of sleeping until they wake, so a worker that is late costs next to nothing.
/// Otherwise `work` gets everything at once. Each element must depend only on shared input.
#[inline(always)]
pub fn for_each_chunk_helped<T, F>(min_elements: usize, out: &mut [T], chunk_len: usize, work: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    #[cfg(any(test, feature = "test-hooks"))]
    let min_elements = FORCED_MIN.get().unwrap_or(min_elements);
    #[cfg(feature = "parallel")]
    {
        if chunk_len > 0 && out.len() >= min_elements {
            let chunks = std::sync::Mutex::new(out.chunks_mut(chunk_len).enumerate());
            let run = || {
                loop {
                    // The lock is released before the work, so a panic in `work` does not poison it.
                    let next = chunks
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .next();
                    let Some((index, chunk)) = next else { break };
                    work(index * chunk_len, chunk);
                }
            };
            // Returns once every helper has run, and passes a panic of any of them on.
            rayon::in_place_scope(|scope| {
                for _ in 1..rayon::current_num_threads() {
                    scope.spawn(|_| run());
                }
                run();
            });
            return;
        }
    }
    let _ = (min_elements, chunk_len);
    work(0, out);
}

/// Calls `work` on bands of consecutive rows that together cover `rows`, and returns the results in row order.
///
/// For kernels whose output length is not known in advance (point lists). With the `parallel` feature and at
/// least [`PARALLEL_MIN_ELEMENTS`] elements (`rows.len() * row_len`) the bands run on the rayon pool; otherwise
/// `work` gets every row at once.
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
        if !rows.is_empty() && rows.len() * row_len >= min {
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

    #[rstest]
    #[case(usize::MAX, 100, 7)]
    #[case(0, 100, 7)]
    #[case(0, 5, 64)]
    #[case(0, 0, 4)]
    #[case(0, 3, 0)]
    fn helped_chunks_cover_every_element_once_at_their_offset(
        #[case] min: usize,
        #[case] len: usize,
        #[case] chunk_len: usize,
    ) {
        let mut out = vec![0usize; len];
        for_each_chunk_helped(min, &mut out, chunk_len, |offset, chunk| {
            for (i, v) in chunk.iter_mut().enumerate() {
                *v += offset + i + 1;
            }
        });
        assert_eq!(out, (1..=len).collect::<Vec<_>>());
    }

    // Without `parallel` there is one chunk, at offset 0.
    #[cfg(feature = "parallel")]
    #[test]
    #[should_panic(expected = "chunk failed")]
    fn a_panic_in_a_helped_chunk_reaches_the_caller() {
        let mut out = vec![0u8; 64];
        for_each_chunk_helped(0, &mut out, 8, |offset, _| {
            assert!(offset != 32, "chunk failed");
        });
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
