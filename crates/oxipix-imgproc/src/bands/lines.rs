//! Unchecked-per-load reads of neighbouring columns, for the median kernels.

/// Lines of one length that a kernel loads neighbouring columns from, without a bounds check per load.
#[derive(Clone, Copy)]
pub(crate) struct Lines<'a, const LINES: usize> {
    lines: [&'a [u8]; LINES],
    len: usize,
}

impl<'a, const LINES: usize> Lines<'a, LINES> {
    pub(crate) fn new(lines: [&'a [u8]; LINES]) -> Self {
        let len = lines.first().map_or(0, |line| line.len());
        assert!(lines.iter().all(|line| line.len() == len));
        Self { lines, len }
    }

    /// The `N`-byte loads that start at most `reach` bytes right of `start`. This is the one check for all of them.
    #[inline(always)]
    pub(crate) fn group<const N: usize>(self, start: usize, reach: usize) -> Group<'a, N, LINES> {
        let last = self
            .len
            .checked_sub(N)
            .and_then(|end| end.checked_sub(reach));
        assert!(last.is_some_and(|last| start <= last));
        Group {
            lines: self.lines,
            start,
            reach,
        }
    }
}

/// The loads of one lane group, made by [`Lines::group`] alone: every line has `start + reach + N` bytes or more.
#[derive(Clone, Copy)]
pub(crate) struct Group<'a, const N: usize, const LINES: usize> {
    lines: [&'a [u8]; LINES],
    start: usize,
    reach: usize,
}

impl<const N: usize, const LINES: usize> Group<'_, N, LINES> {
    /// The `N` bytes of `line` that lie `offset <= reach` bytes right of the group's start.
    #[inline(always)]
    pub(crate) fn load(&self, line: usize, offset: usize) -> [u8; N] {
        assert!(offset <= self.reach);
        let line = self.lines[line];
        // SAFETY: `start + offset + N <= start + reach + N <= line.len()`, by the check in `Lines::group` and the
        // assertion above.
        unsafe {
            line.as_ptr()
                .add(self.start + offset)
                .cast::<[u8; N]>()
                .read_unaligned()
        }
    }
}
