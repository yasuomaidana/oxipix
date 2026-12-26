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
        // The shared bands never split a row, so a row of `per_band` rows is a band. They put two of these long rows
        // in one only past eight bands per thread, so `bands` is held to that.
        let bands = bands.clamp(1, rayon::current_num_threads() * 8);
        let per_band = (self.len() / row_len.max(1)).div_ceil(bands).max(1);
        run_rows(self, threshold, per_band * row_len, &|first, band| {
            work(first * per_band, band)
        })
    }
}
