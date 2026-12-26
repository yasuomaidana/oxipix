//! A chosen number of bands, with the calling thread taking part.

use super::{OutBuf, run_rows};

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
        let per_band = (self.len() / row_len.max(1)).div_ceil(bands.max(1)).max(1);
        // The shared bands never split a row, so a row of `per_band` rows is a band. There are too few of these
        // long rows for the shared splitting to put two in one unless `bands` is over eight per thread.
        run_rows(self, threshold, per_band * row_len, &|first, band| {
            work(first * per_band, band)
        })
    }
}
