//! New pictures that are written once, from the first row to the last, without clearing their memory first.

use image::RgbaImage;
use oxipix_core::rows::for_each_shared_band;
use std::mem::MaybeUninit;
use std::ops::Range;

/// Bytes of a new picture below which the calling thread writes it alone.
const PARALLEL_MIN_BYTES: usize = 1 << 20;

/// Bytes of a cache line.
const LINE: usize = 64;
/// Bytes from which a copy starts with a full cache line. Shorter ones gain less than the extra step costs.
const LONG_COPY: usize = 1 << 10;

/// A band of whole rows of a new picture, written from its first byte to its last.
pub(crate) struct Strip<'a> {
    slots: &'a mut [MaybeUninit<u8>],
    /// How many of the slots have been written, from the first one on.
    written: usize,
}

impl Strip<'_> {
    /// Writes `bytes` after what has been written.
    #[inline(always)]
    pub(crate) fn copy(&mut self, bytes: &[u8]) {
        if !cfg!(target_arch = "x86_64") || bytes.len() < LONG_COPY {
            self.put(bytes);
            return;
        }
        // A `Vec<u8>` starts anywhere in a cache line, and `memcpy` of some x86_64 processors and C libraries is slower
        // into such memory. So one line is written as it comes, and the rest from the next border of a line on. On Apple
        // processors the same step makes long copies half as slow again.
        let start = self.slots[self.written..].as_ptr().addr();
        let head = LINE - start % LINE;
        self.put(&bytes[..LINE]);
        self.written -= LINE - head;
        self.put(&bytes[head..]);
    }

    /// [`Self::copy`] in one step.
    #[inline(always)]
    fn put(&mut self, bytes: &[u8]) {
        let slots = &mut self.slots[self.written..][..bytes.len()];
        // SAFETY: `slots` is as long as `bytes`, and cannot overlap it because it is borrowed mutably. A `u8` is a
        // valid `MaybeUninit<u8>`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr().cast(), slots.as_mut_ptr(), slots.len());
        }
        self.written += bytes.len();
    }

    /// Writes the given columns of the given rows of `img`.
    pub(crate) fn copy_rows(&mut self, img: &RgbaImage, rows: Range<usize>, columns: Range<usize>) {
        let stride = img.width() as usize * 4;
        if columns.len() * 4 == stride {
            self.copy(&img.as_raw()[rows.start * stride..rows.end * stride]);
            return;
        }
        for y in rows {
            self.copy(&img.as_raw()[y * stride..][columns.start * 4..columns.end * 4]);
        }
    }
}

/// A picture of `width` x `height` pixels, neither of them 0. `work` gets bands of rows, with the `parallel` feature
/// on several threads, and must write each of them to its end.
pub(crate) fn paint(
    (width, height): (u32, u32),
    work: impl Fn(Range<usize>, &mut Strip) + Sync,
) -> RgbaImage {
    let row_len = width as usize * 4;
    let len = row_len
        .checked_mul(height as usize)
        .expect("a picture that fits in memory");
    let mut out: Vec<u8> = Vec::with_capacity(len);
    let slots = &mut out.spare_capacity_mut()[..len];
    for_each_shared_band(PARALLEL_MIN_BYTES, slots, row_len, |first, slots| {
        let rows = first..first + slots.len() / row_len;
        let mut strip = Strip { slots, written: 0 };
        work(rows, &mut strip);
        assert_eq!(strip.written, strip.slots.len(), "a band has a gap");
    });
    // SAFETY: the bands cover the first `len` bytes of the capacity. `Strip` counts a byte as written only after
    // writing it and every one before it, and each band was just checked to be written to its end. A panic in a band
    // does not get here.
    unsafe { out.set_len(len) };
    RgbaImage::from_raw(width, height, out).expect("four bytes per pixel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use oxipix_core::testing::with_min_elements;
    use rstest::rstest;

    #[rstest]
    #[case::whole_rows(0..7)]
    #[case::some_columns(2..5)]
    fn rows_are_copied_in_order(#[case] columns: Range<usize>) {
        let img = RgbaImage::from_fn(7, 40, |x, y| Rgba([x as u8, y as u8, 3, 4]));
        let width = columns.len() as u32;
        for min in [usize::MAX, 0] {
            let copy = with_min_elements(min, || {
                paint((width, 40), |rows, strip| {
                    strip.copy_rows(&img, rows, columns.clone());
                })
            });
            let left = columns.start as u32;
            assert_eq!(
                copy,
                RgbaImage::from_fn(width, 40, |x, y| *img.get_pixel(left + x, y))
            );
        }
    }

    /// Copies of every length around the one from which they are split, to every place in a cache line.
    #[test]
    fn long_copies_are_whole_wherever_they_start() {
        let bytes: Vec<u8> = (0..LONG_COPY + 200).map(|i| (i * 31 % 251) as u8).collect();
        for len in [LONG_COPY - 1, LONG_COPY, LONG_COPY + 65, LONG_COPY + 200] {
            for before in 0..LINE {
                let after = (4 - (before + len) % 4) % 4;
                let parts = [&bytes[..before], &bytes[..len], &bytes[..after]];
                let width = (before + len + after) / 4;
                let row = paint((width as u32, 1), |_, strip| {
                    parts.iter().for_each(|part| strip.copy(part));
                });
                assert_eq!(row.into_raw(), parts.concat());
            }
        }
    }

    #[test]
    #[should_panic(expected = "a band has a gap")]
    fn a_band_that_is_not_full_is_refused() {
        paint((3, 3), |_, strip| strip.copy(&[1; 35]));
    }
}
