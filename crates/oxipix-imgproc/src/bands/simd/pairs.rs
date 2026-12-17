//! [`OutBuf`] writers that hand out two rows at a time.

use super::{OutBuf, check_slice};

impl<'a> OutBuf<'a> {
    /// Writes the buffer two `row_len`-byte rows at a time (the last chunk may be one row), verifying every
    /// chunk's returned slice. `write` gets the index of the chunk's first row.
    pub(crate) fn write_row_pairs(
        self,
        row_len: usize,
        mut write: impl FnMut(usize, OutBuf<'_>) -> &mut [u8],
    ) -> &'a mut [u8] {
        for (i, pair) in self.0.chunks_mut(2 * row_len).enumerate() {
            check_slice(pair, |buf| write(2 * i, buf));
        }
        // SAFETY: every chunk of `self.0` was passed to `write` and verified in pointer and length.
        unsafe { self.assume_init() }
    }

    /// Writes a buffer of two rows of `row_len` bytes with `write`, which gets the two rows and returns what it
    /// wrote to each; both are verified.
    pub(crate) fn write_two(
        self,
        row_len: usize,
        write: impl for<'b> FnOnce(OutBuf<'b>, OutBuf<'b>) -> (&'b mut [u8], &'b mut [u8]),
    ) -> &'a mut [u8] {
        assert_eq!(self.0.len(), 2 * row_len);
        let (first, second) = self.0.split_at_mut(row_len);
        let pointers = (first.as_ptr().cast::<u8>(), second.as_ptr().cast::<u8>());
        let (done_first, done_second) = write(OutBuf(first), OutBuf(second));
        assert_eq!(
            (done_first.as_ptr(), done_first.len()),
            (pointers.0, row_len)
        );
        assert_eq!(
            (done_second.as_ptr(), done_second.len()),
            (pointers.1, row_len)
        );
        // SAFETY: both rows were written and verified in pointer and length.
        unsafe { self.assume_init() }
    }
}
