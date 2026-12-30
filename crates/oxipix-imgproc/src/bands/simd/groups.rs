//! [`OutBuf`] written a group of lanes at a time, in one row or in two.

use std::mem::MaybeUninit;

use super::OutBuf;

/// Writes `bytes` to `slots`, which are as many.
#[inline(always)]
fn write_group<const N: usize>(slots: &mut [MaybeUninit<u8>], bytes: [u8; N]) {
    for (slot, byte) in slots.iter_mut().zip(bytes) {
        slot.write(byte);
    }
}

/// Writes the groups that begin `start` bytes into the upper row and, where there is one, into the lower row.
#[inline(always)]
fn write_pair<const N: usize>(
    upper: &mut [MaybeUninit<u8>],
    lower: &mut [MaybeUninit<u8>],
    start: usize,
    [above, below]: [[u8; N]; 2],
) {
    write_group(&mut upper[start..][..N], above);
    if !lower.is_empty() {
        write_group(&mut lower[start..][..N], below);
    }
}

impl<'a> OutBuf<'a> {
    /// Writes one row of `row_len` bytes, or two, `N` bytes at a time: `group(start)` gives the bytes from
    /// `start` of the first and of the second row. The last group of a row overlaps the one before it.
    #[inline(always)]
    pub(crate) fn write_groups<const N: usize>(
        self,
        row_len: usize,
        group: impl FnMut(usize) -> [[u8; N]; 2],
    ) -> &'a mut [u8] {
        self.write_split(row_len, 1, group)
    }

    /// [`OutBuf::write_groups`] for a kernel with a faster way through the inside of a row: the groups that start
    /// at least `N` bytes into the row and end at least `reach` bytes before its end come from `inside`, which may
    /// therefore read that far around them, and the others from `group`. They are two closures so that the loop
    /// over the inside of a row has no choice to make.
    pub(crate) fn write_groups_inside<const N: usize>(
        self,
        row_len: usize,
        reach: usize,
        mut inside: impl FnMut(usize) -> [[u8; N]; 2],
        group: impl FnMut(usize) -> [[u8; N]; 2],
    ) -> &'a mut [u8] {
        let after_inside = (row_len.saturating_sub(reach) / N.max(1)).max(1);
        let (upper, lower) = self.0.split_at_mut(row_len);
        for i in 1..after_inside {
            write_pair(upper, lower, i * N, inside(i * N));
        }
        self.write_split(row_len, after_inside, group)
    }

    /// Writes the first group of the rows and those from number `after_inside` on, then hands the rows over: the
    /// groups in between are already written.
    #[inline(always)]
    fn write_split<const N: usize>(
        self,
        row_len: usize,
        after_inside: usize,
        mut group: impl FnMut(usize) -> [[u8; N]; 2],
    ) -> &'a mut [u8] {
        assert!(row_len >= N && (self.0.len() == row_len || self.0.len() == 2 * row_len));
        let (upper, lower) = self.0.split_at_mut(row_len);
        let groups = row_len.div_ceil(N);
        let after_inside = after_inside.min(groups);
        // One place where `group` is called, so that it is inlined there.
        for i in 0..=groups - after_inside {
            let index = if i == 0 { 0 } else { after_inside + i - 1 };
            let start = (index * N).min(row_len - N);
            write_pair(upper, lower, start, group(start));
        }
        // SAFETY: the groups cover `0..row_len`, so every byte of the one or two rows was written.
        unsafe { self.assume_init() }
    }
}
