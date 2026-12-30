//! The rows of a picture on the bands of [`crate::rows`].

use super::{OutBuf, check_slice};
use std::mem::MaybeUninit;

/// The work on one band of rows: the number of its first row and the band.
pub(crate) type RowWork<'w> = dyn for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync + 'w;

#[cfg(all(
    feature = "parallel",
    not(all(feature = "apple-pool", target_vendor = "apple"))
))]
pub(in crate::bands) fn run_rows<'a>(
    out: OutBuf<'a>,
    threshold: usize,
    row_len: usize,
    work: &RowWork<'_>,
) -> &'a mut [u8] {
    run_rows_on(out, threshold, row_len, work, false)
}

/// [`run_rows`]; with `taken` a thread of the pool takes bands itself
/// ([`crate::rows::for_each_taken_band`]).
pub(in crate::bands) fn run_rows_on<'a>(
    out: OutBuf<'a>,
    threshold: usize,
    row_len: usize,
    work: &RowWork<'_>,
    taken: bool,
) -> &'a mut [u8] {
    let adapter = |first: usize, band: &mut [MaybeUninit<u8>]| {
        check_slice(band, |buf| work(first, buf));
    };
    // The same threshold in tests and in production; tests force it through `with_min_elements`.
    if taken {
        crate::rows::for_each_taken_band(threshold, &mut *out.0, row_len, &adapter);
    } else {
        crate::rows::for_each_shared_band(threshold, &mut *out.0, row_len, adapter);
    }
    // SAFETY: either function executed `adapter` across all rows and verified every band's slice.
    unsafe { out.assume_init() }
}
