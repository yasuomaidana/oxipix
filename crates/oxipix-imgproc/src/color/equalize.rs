//! Histogram equalisation of 8-bit grey images (`cv::equalizeHist`).
//!
//! Three steps: the histogram, the 256-entry table from its running sum, and the lookup of every pixel
//! (the `lut` module). With the `parallel` feature, pictures of a quarter of a megapixel or more run the first and
//! the last on row bands: the first pass counts each band's rows and leaves a copy of them in the output, the
//! second looks the pixels up again; both passes touch the output pages, so the page faults spread over the
//! threads too.

use super::lut;
use super::threshold::histogram;
use crate::bands::{OutBuf, filled, for_each_band, splits};
use image::GrayImage;
use std::sync::{Mutex, PoisonError};

/// Pixels from which the two passes run on bands, when the `parallel` feature is on.
const PARALLEL_FROM: usize = 1 << 18;

/// A way to equalise the bytes of rows of the given width.
type Way = fn(&[u8], usize) -> Vec<u8>;

/// Spreads the grey levels so their cumulative distribution is as close to linear as possible:
/// `lut[i] = round((cdf(i) - cdf_min) / (n - cdf_min) * 255)`. A flat picture is returned as it is.
#[must_use]
pub fn equalize_hist(image: &GrayImage) -> GrayImage {
    let src = image.as_raw();
    let width = image.width() as usize;
    let way: [Way; 2] = [serial, banded];
    let run = way[usize::from(splits(PARALLEL_FROM, src.len()))];
    let data = if width == 0 || image.height() == 0 {
        Vec::new()
    } else {
        run(src, width)
    };
    GrayImage::from_raw(image.width(), image.height(), data)
        .expect("same length as the input buffer")
}

/// The equalised bytes of `src` (rows of `width`) on the calling thread.
fn serial(src: &[u8], _: usize) -> Vec<u8> {
    let table = table(&histogram(src));
    filled(src.len(), |out| lut::apply(src, &table, out))
}

/// The equalised bytes of `src` (rows of `width`) counted and mapped on row bands.
fn banded(src: &[u8], width: usize) -> Vec<u8> {
    two_passes(src, width, PARALLEL_FROM)
}

/// The lookup table of a histogram: the identity for a flat picture, which equalisation leaves as it is.
fn table(counts: &[u32; 256]) -> [u8; 256] {
    let total: u64 = counts.iter().map(|c| u64::from(*c)).sum();
    let first = counts.iter().copied().find(|c| *c > 0).map_or(0, u64::from);
    if first == total {
        return std::array::from_fn(|i| i as u8);
    }
    let mut running = 0u64;
    std::array::from_fn(|i| {
        running += u64::from(counts[i]);
        (running.saturating_sub(first) as f64 / (total - first) as f64 * 255.0).round() as u8
    })
}

/// The equalised bytes of `src` (rows of `width`), counting on row bands first and mapping on them second.
fn two_passes(src: &[u8], width: usize, threshold: usize) -> Vec<u8> {
    let counts = Mutex::new([0u32; 256]);
    filled(src.len(), |out| {
        let copy = for_each_band(threshold, out, width, |first, band| {
            let rows = &src[first * width..][..band.len()];
            let part = histogram(rows);
            let mut all = counts.lock().unwrap_or_else(PoisonError::into_inner);
            all.iter_mut().zip(part).for_each(|(a, p)| *a += p);
            drop(all);
            band.zip_from(rows, rows, |p, _| p)
        });
        let table = table(&counts.lock().unwrap_or_else(PoisonError::into_inner));
        // SAFETY: `copy` is the whole of `out`, initialised, and nothing else refers to it.
        let out = unsafe { OutBuf::from_raw_parts_mut(copy.as_mut_ptr(), copy.len()) };
        for_each_band(threshold, out, width, |first, band| {
            lut::apply(&src[first * width..][..band.len()], &table, band)
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use image::Luma;
    use rstest::rstest;

    #[test]
    fn a_two_level_picture_is_stretched_to_the_full_range() {
        let image = GrayImage::from_fn(10, 10, |x, _| Luma([if x < 5 { 100 } else { 110 }]));
        let out = equalize_hist(&image);
        assert_eq!(
            (out.get_pixel(0, 0).0[0], out.get_pixel(9, 0).0[0]),
            (0, 255)
        );
    }

    #[test]
    fn levels_keep_their_order_and_flat_pictures_stay_flat() {
        let ramp = GrayImage::from_fn(64, 4, |x, _| Luma([(x * 2) as u8]));
        let out = equalize_hist(&ramp);
        assert!(out.as_raw().windows(2).take(63).all(|w| w[0] <= w[1]));
        assert_eq!(out.get_pixel(63, 0).0[0], 255);
        let flat = GrayImage::from_pixel(5, 5, Luma([77]));
        assert_eq!(equalize_hist(&flat), flat);
        assert_eq!(equalize_hist(&GrayImage::new(0, 0)), GrayImage::new(0, 0));
    }

    /// OpenCV's `equalizeHist` as the tutorial states it, one pixel at a time.
    fn reference(image: &GrayImage) -> Vec<u8> {
        let mut counts = [0u64; 256];
        image
            .as_raw()
            .iter()
            .for_each(|p| counts[usize::from(*p)] += 1);
        let total = image.as_raw().len() as u64;
        let first = counts.iter().copied().find(|c| *c > 0).unwrap_or(0);
        if first == total {
            return image.as_raw().clone();
        }
        let scale = 255.0 / (total - first) as f64;
        let mut sum = 0u64;
        let lut: Vec<u8> = counts
            .iter()
            .map(|c| {
                sum += c;
                (sum.saturating_sub(first) as f64 * scale).round() as u8
            })
            .collect();
        image
            .as_raw()
            .iter()
            .map(|p| lut[usize::from(*p)])
            .collect()
    }

    #[rstest]
    #[case(1, 1)]
    #[case(3, 5)]
    #[case(97, 61)]
    #[case(640, 3)]
    fn the_output_follows_the_definition_pixel_by_pixel(#[case] w: u32, #[case] h: u32) {
        let image = noise(w, h, 5);
        assert_eq!(equalize_hist(&image).into_raw(), reference(&image));
    }

    #[rstest]
    #[case(97, 61)]
    #[case(64, 129)]
    #[case(3, 2000)]
    fn the_two_passes_on_bands_equal_the_one_pass(#[case] w: u32, #[case] h: u32) {
        let image = noise(w, h, 9);
        let banded = with_min_elements(0, || two_passes(image.as_raw(), w as usize, 0));
        assert_eq!(banded, equalize_hist(&image).into_raw());
    }

    #[test]
    fn both_ways_give_the_same_bytes() {
        let image = noise(40, 30, 3);
        let width = image.width() as usize;
        assert_eq!(serial(image.as_raw(), width), banded(image.as_raw(), width));
        assert_eq!(
            serial(image.as_raw(), width),
            equalize_hist(&image).into_raw()
        );
    }

    #[test]
    fn a_flat_picture_passes_the_two_passes_unchanged() {
        let flat = GrayImage::from_pixel(70, 40, Luma([77]));
        let banded = with_min_elements(0, || two_passes(flat.as_raw(), 70, 0));
        assert_eq!(banded, flat.into_raw());
    }
}
