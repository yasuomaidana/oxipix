//! Threshold against the mean of the window around each pixel.

use crate::rows::{clamp_row, for_each_band, pad_row};
use image::GrayImage;

/// Largest radius whose window sums, times a grey level and an offset, fit 32 bits.
const MAX_RADIUS: u32 = 1023;

/// 255 where the pixel is above the mean of the `2 * radius + 1` square window around it minus `offset`, 0
/// elsewhere: `cv::adaptiveThreshold` with `ADAPTIVE_THRESH_MEAN_C`, `THRESH_BINARY` and a maximum of 255.
///
/// As in OpenCV, pixels outside the picture repeat the nearest edge pixel, the mean is rounded to a whole grey level
/// and `offset` (the `C` of OpenCV) is rounded up to a whole number. An `offset` of 1 therefore keeps the pixels
/// that are at least the mean.
///
/// The output is byte-identical to OpenCV 5.1 up to a radius of 81 (`blockSize` 163). Above it, OpenCV's `f32` mean
/// can land on the other side of a half than the exact mean used here, which moves the mean by one level in rare
/// windows.
///
/// # Panics
///
/// Panics when `radius` is 0 (OpenCV refuses that window too) or larger than 1023, or when `offset` is NaN.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::threshold::adaptive_threshold;
///
/// // A dark stroke on a page that gets brighter to the right.
/// let page = GrayImage::from_fn(60, 20, |x, _| Luma([if x == 30 { 60 } else { 80 + 2 * x as u8 }]));
/// let binary = adaptive_threshold(&page, 5, 10.0);
/// assert!(binary.enumerate_pixels().all(|(x, _, p)| p.0[0] == if x == 30 { 0 } else { 255 }));
/// ```
#[must_use]
pub fn adaptive_threshold(image: &GrayImage, radius: u32, offset: f32) -> GrayImage {
    assert!(
        (1..=MAX_RADIUS).contains(&radius),
        "the radius must be 1 to {MAX_RADIUS}"
    );
    assert!(!offset.is_nan(), "the offset must be a number");
    let (width, height) = image.dimensions();
    let mut out = GrayImage::new(width, height);
    if out.is_empty() {
        return out;
    }
    let (row_len, radius) = (width as usize, radius as usize);
    // A difference of two grey levels is never beyond 255, so a larger offset changes nothing.
    let offset = offset.ceil().clamp(-256.0, 256.0) as i32;
    for_each_band(&mut out, row_len, |first, band| {
        let mut window = Window::new(image.as_raw(), row_len, radius, first);
        for (k, row) in band.chunks_exact_mut(row_len).enumerate() {
            if k > 0 {
                window.move_to(first + k);
            }
            window.compare(first + k, offset, row);
        }
    });
    out
}

/// The sums of the windows around the pixels of one row.
struct Window<'a> {
    data: &'a [u8],
    row_len: usize,
    radius: usize,
    /// Sum of every column over the rows of the window.
    columns: Vec<i32>,
    /// `columns` with the edges repeated, and the window sums made from it.
    padded: Vec<i32>,
    sums: Vec<i32>,
}

impl<'a> Window<'a> {
    /// The windows around row `y`.
    fn new(data: &'a [u8], row_len: usize, radius: usize, y: usize) -> Self {
        let mut window = Self {
            data,
            row_len,
            radius,
            columns: vec![0; row_len],
            padded: Vec::with_capacity(row_len + 2 * radius),
            sums: vec![0; row_len],
        };
        for dy in 0..=2 * radius {
            let row = window.source(y, dy as isize - radius as isize);
            add(&mut window.columns, row);
        }
        window
    }

    /// The source row `dy` below row `y`, the nearest one when that is outside the picture.
    fn source(&self, y: usize, dy: isize) -> &'a [u8] {
        let row = clamp_row(y, dy, self.data.len() / self.row_len);
        &self.data[row * self.row_len..][..self.row_len]
    }

    /// Moves the windows from row `y - 1` to row `y`.
    fn move_to(&mut self, y: usize) {
        let radius = self.radius as isize;
        let (enters, leaves) = (self.source(y, radius), self.source(y - 1, -radius));
        for ((sum, &new), &old) in self.columns.iter_mut().zip(enters).zip(leaves) {
            *sum += i32::from(new) - i32::from(old);
        }
    }

    /// Writes 255 where the pixel of row `y` is above its mean minus `offset`, 0 elsewhere.
    fn compare(&mut self, y: usize, offset: i32, out: &mut [u8]) {
        let side = 2 * self.radius + 1;
        pad_row(&self.columns, 1, self.radius, &mut self.padded);
        let mut sum: i32 = self.padded[..side - 1].iter().sum();
        let ends = self.padded.iter().zip(&self.padded[side - 1..]);
        for (total, (leaves, enters)) in self.sums.iter_mut().zip(ends) {
            sum += enters;
            *total = sum;
            sum -= leaves;
        }
        // `mean = (sum + half) / area` is below `level = pixel + offset` exactly when `sum + half < area * level`.
        let area = (side * side) as i32;
        let half = area / 2;
        for ((byte, &pixel), &sum) in out.iter_mut().zip(self.source(y, 0)).zip(&self.sums) {
            let above = area * (i32::from(pixel) + offset) > sum + half;
            *byte = if above { 255 } else { 0 };
        }
    }
}

/// Adds a row of pixels to the column sums.
fn add(columns: &mut [i32], row: &[u8]) {
    for (sum, &pixel) in columns.iter_mut().zip(row) {
        *sum += i32::from(pixel);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::Luma;
    use rstest::rstest;

    /// The definition, one pixel at a time.
    fn pixel_by_pixel(image: &GrayImage, radius: i64, offset: i64) -> GrayImage {
        let (w, h) = (i64::from(image.width()), i64::from(image.height()));
        let at = |x: i64, y: i64| {
            let p = image.get_pixel(x.clamp(0, w - 1) as u32, y.clamp(0, h - 1) as u32);
            i64::from(p.0[0])
        };
        let area = (2 * radius + 1).pow(2);
        GrayImage::from_fn(image.width(), image.height(), |x, y| {
            let (x, y) = (i64::from(x), i64::from(y));
            let sum: i64 = (-radius..=radius)
                .flat_map(|dy| (-radius..=radius).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| at(x + dx, y + dy))
                .sum();
            let mean = (sum + area / 2) / area;
            Luma([if at(x, y) > mean - offset { 255 } else { 0 }])
        })
    }

    #[rstest]
    fn the_mask_equals_the_per_pixel_definition(
        #[values((1, 1), (1, 9), (9, 1), (31, 17))] size: (u32, u32),
        #[values(1, 2, 12, 40)] radius: u32,
        #[values((0.0, 0), (1.0, 1), (2.5, 3), (-2.5, -2), (1e9, 256), (-1e9, -256))] offset: (
            f32,
            i64,
        ),
    ) {
        let image = noise(size.0, size.1, 9);
        let want = pixel_by_pixel(&image, i64::from(radius), offset.1);
        assert_eq!(adaptive_threshold(&image, radius, offset.0), want);
    }

    #[test]
    fn the_largest_window_of_white_does_not_overflow() {
        let white = GrayImage::from_pixel(3, 2, Luma([255]));
        let count = |offset| {
            let mask = adaptive_threshold(&white, MAX_RADIUS, offset);
            mask.iter().filter(|v| **v == 255).count()
        };
        assert_eq!((count(256.0), count(1.0), count(0.0)), (6, 6, 0));
        assert_eq!(count(-256.0), 0);
    }

    #[rstest]
    #[case(0, 4)]
    #[case(4, 0)]
    fn an_empty_picture_stays_empty(#[case] width: u32, #[case] height: u32) {
        let mask = adaptive_threshold(&GrayImage::new(width, height), 2, 0.0);
        assert_eq!(mask.dimensions(), (width, height));
    }

    #[rstest]
    #[case(0)]
    #[case(MAX_RADIUS + 1)]
    #[should_panic(expected = "the radius must be 1 to 1023")]
    fn a_window_that_opencv_or_the_sums_cannot_take_is_refused(#[case] radius: u32) {
        let _ = adaptive_threshold(&GrayImage::new(4, 4), radius, 0.0);
    }

    #[test]
    #[should_panic(expected = "the offset must be a number")]
    fn an_offset_that_is_not_a_number_is_refused() {
        let _ = adaptive_threshold(&GrayImage::new(4, 4), 1, f32::NAN);
    }
}
