//! The sixteen ring rows of one picture row, read a vector at a time without a bounds check per row.

use super::super::lanes::Lanes;

/// Sixteen rows, each at least `len` bytes long.
pub(in crate::detect) struct Ring<'a> {
    rows: [&'a [u8]; 16],
    len: usize,
}

impl<'a> Ring<'a> {
    /// The first `len` bytes of every row; panics when one is shorter.
    pub(in crate::detect) fn new(rows: [&'a [u8]; 16], len: usize) -> Self {
        Self {
            rows: rows.map(|row| &row[..len]),
            len,
        }
    }

    /// The `V::N` bytes of row `k` starting at `at`. All sixteen rows share one length, so the single
    /// comparison against it is the same for every call at one `at` and the compiler keeps just one.
    #[inline(always)]
    pub(in crate::detect) fn block<V: Lanes>(&self, k: usize, at: usize) -> &[u8] {
        assert!(at + V::N <= self.len);
        // SAFETY: `new` cut every row to `len` bytes, so `at + V::N <= len` makes the range inside row `k`,
        // and the borrow of `self` keeps the row alive.
        unsafe { std::slice::from_raw_parts(self.rows[k].as_ptr().add(at), V::N) }
    }
}
