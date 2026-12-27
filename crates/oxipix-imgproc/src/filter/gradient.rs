//! Sobel and Laplacian derivatives of 8-bit images into 16-bit signed responses.
//!
//! [`sobel_x`] and the Laplacian sum three rows in one pass; [`sobel_y`] is separable, two passes of
//! element-wise `i16` adds of shifted row slices. With `parallel`, [`sobel_x`], the Laplacian and
//! [`normalize_abs`] run on row bands of the rayon pool. Pixels outside the picture repeat the nearest edge pixel.

use super::simd::gradient;
use crate::rows::{clamp_row, for_each_band, for_each_band_from, map_row_bands, pad_row};
use image::{GrayImage, ImageBuffer, Luma};

/// A signed derivative response.
pub type Response = ImageBuffer<Luma<i16>, Vec<i16>>;

/// `out[i] = f(a[i], b[i], c[i])` over three equally long slices.
fn combine3(a: &[i16], b: &[i16], c: &[i16], out: &mut [i16], f: impl Fn(i16, i16, i16) -> i16) {
    let triples = a.iter().zip(b).zip(c).zip(out);
    triples.for_each(|(((x, y), z), o)| *o = f(*x, *y, *z));
}

/// The picture as `i16` rows of three differently shifted views: `(left, centre, right)` per output pixel,
/// combined by `f`, for every row.
fn horizontal(image: &GrayImage, f: impl Fn(i16, i16, i16) -> i16) -> Vec<i16> {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let (mut padded, mut wide, mut out) = (Vec::new(), vec![0i16; w + 2], vec![0i16; w * h]);
    for (src, dst) in image.as_raw().chunks_exact(w).zip(out.chunks_exact_mut(w)) {
        pad_row(src, 1, 1, &mut padded);
        wide.iter_mut()
            .zip(&padded)
            .for_each(|(d, s)| *d = i16::from(*s));
        combine3(&wide[..w], &wide[1..=w], &wide[2..], dst, &f);
    }
    out
}

/// Combines rows `y - 1`, `y` and `y + 1` of an `i16` plane element-wise with `f`.
fn vertical(plane: &[i16], size: (usize, usize), f: impl Fn(i16, i16, i16) -> i16) -> Vec<i16> {
    let (w, h) = size;
    let mut out = vec![0i16; w * h];
    for (y, dst) in out.chunks_exact_mut(w).enumerate() {
        let row = |dy: isize| &plane[clamp_row(y, dy, h) * w..][..w];
        combine3(row(-1), row(0), row(1), dst, &f);
    }
    out
}

fn response(image: &GrayImage, data: Vec<i16>) -> Response {
    ImageBuffer::from_raw(image.width(), image.height(), data).expect("one value per pixel")
}

/// Sobel derivative along x: `[1 2 1]^T * [-1 0 1]`.
#[must_use]
pub fn sobel_x(image: &GrayImage) -> Response {
    if image.as_raw().is_empty() {
        return response(image, Vec::new());
    }
    let width = image.width() as usize;
    response(image, gradient::sobel_x(image.as_raw(), width))
}

/// Sobel derivative along y: `[1 0 -1]^T * [1 2 1]`, positive towards larger y.
#[must_use]
pub fn sobel_y(image: &GrayImage) -> Response {
    if image.as_raw().is_empty() {
        return response(image, Vec::new());
    }
    let size = (image.width() as usize, image.height() as usize);
    let across = horizontal(image, |l, c, r| l + 2 * c + r);
    response(image, vertical(&across, size, |a, _, c| c - a))
}

/// Pixels below which [`laplacian`] stays on the calling thread: a row costs so little that waking the pool for
/// a smaller picture takes longer than the sum.
const LAPLACIAN_PARALLEL_MIN: usize = 1 << 19;

/// `out[x] = up[x] + down[x] + row[x - 1] + row[x + 1] - 4 * row[x]` over one row, repeating the edge pixels.
fn laplacian_row(up: &[u8], row: &[u8], down: &[u8], out: &mut [i16]) {
    let w = row.len();
    let at = |x: usize, left: usize, right: usize| {
        let ring = i16::from(up[x]) + i16::from(down[x]) + i16::from(row[left]);
        ring + i16::from(row[right]) - 4 * i16::from(row[x])
    };
    out[0] = at(0, 0, 1.min(w - 1));
    out[w - 1] = at(w - 1, w.saturating_sub(2), w - 1);
    let Some(inner) = w.checked_sub(2) else {
        return;
    };
    let sides = row[..inner].iter().zip(&row[2..]);
    let ends = up[1..=inner].iter().zip(&down[1..=inner]);
    let values = sides.zip(ends).zip(&row[1..=inner]);
    for (o, (((l, r), (u, d)), c)) in out[1..=inner].iter_mut().zip(values) {
        let ring = i16::from(*u) + i16::from(*d) + i16::from(*l) + i16::from(*r);
        *o = ring - 4 * i16::from(*c);
    }
}

/// Laplacian with the 4-neighbour kernel `[[0 1 0] [1 -4 1] [0 1 0]]` (`cv::Laplacian`, `ksize = 1`).
#[must_use]
pub fn laplacian(image: &GrayImage) -> Response {
    if image.as_raw().is_empty() {
        return response(image, Vec::new());
    }
    let (w, h) = (image.width() as usize, image.height() as usize);
    let raw = image.as_raw();
    let mut data = vec![0i16; w * h];
    for_each_band_from(LAPLACIAN_PARALLEL_MIN, &mut data, w, |first, band| {
        for (y, out) in (first..).zip(band.chunks_exact_mut(w)) {
            let row = |dy: isize| &raw[clamp_row(y, dy, h) * w..][..w];
            laplacian_row(row(-1), row(0), row(1), out);
        }
    });
    response(image, data)
}

/// `|response|` saturated to 255 (`cv::convertScaleAbs`).
#[must_use]
pub fn scale_abs(response: &Response) -> GrayImage {
    let data = gradient::magnitudes(response);
    GrayImage::from_raw(response.width(), response.height(), data).expect("one byte per value")
}

/// The largest magnitude of `values`.
fn magnitude(values: &[i16]) -> u16 {
    values.iter().fold(0, |most, v| most.max(v.unsigned_abs()))
}

/// `|response|` scaled so the strongest value becomes 255.
#[must_use]
pub fn normalize_abs(response: &Response) -> GrayImage {
    let values = response.as_raw().as_slice();
    let w = (response.width() as usize).max(1);
    let strongest = map_row_bands(0..values.len() / w, w, |rows| {
        magnitude(&values[rows.start * w..rows.end * w])
    });
    let divisor = f32::from(strongest.into_iter().fold(1, u16::max));
    let mut data = vec![0u8; values.len()];
    for_each_band(&mut data, w, |first, band| {
        for (o, v) in band.iter_mut().zip(&values[first * w..]) {
            // Equal to the integer quotient: the product is exact in `f32`, and a quotient that is not whole
            // is at least 1/32768 below the next integer, more than `f32` rounds by under 256.
            *o = (f32::from(v.unsigned_abs()) * 255.0 / divisor) as u8;
        }
    });
    GrayImage::from_raw(response.width(), response.height(), data).expect("one byte per value")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use rstest::rstest;

    /// The 3x3 kernel applied directly with replicated edges (correlation, row-major).
    fn direct(image: &GrayImage, kernel: [i16; 9]) -> Vec<i16> {
        let (w, h) = (i64::from(image.width()), i64::from(image.height()));
        (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                (0..9)
                    .map(|k| {
                        let (px, py) = (
                            (x + k % 3 - 1).clamp(0, w - 1),
                            (y + k / 3 - 1).clamp(0, h - 1),
                        );
                        kernel[k as usize] * i16::from(image.get_pixel(px as u32, py as u32).0[0])
                    })
                    .sum()
            })
            .collect()
    }

    #[rstest]
    #[case(17, 11)]
    #[case(1, 1)]
    #[case(2, 3)]
    fn derivatives_equal_the_direct_kernels(#[case] w: u32, #[case] h: u32) {
        let image = noise(w, h, 21);
        assert_eq!(
            sobel_x(&image).into_raw(),
            direct(&image, [-1, 0, 1, -2, 0, 2, -1, 0, 1])
        );
        assert_eq!(
            sobel_y(&image).into_raw(),
            direct(&image, [-1, -2, -1, 0, 0, 0, 1, 2, 1])
        );
        assert_eq!(
            laplacian(&image).into_raw(),
            direct(&image, [0, 1, 0, 1, -4, 1, 0, 1, 0])
        );
    }

    #[test]
    fn a_ramp_has_a_constant_gradient_and_no_curvature() {
        let ramp = GrayImage::from_fn(12, 6, |x, _| Luma([(x * 10) as u8]));
        assert_eq!(sobel_x(&ramp).get_pixel(5, 3).0[0], 80);
        assert_eq!(sobel_y(&ramp).get_pixel(5, 3).0[0], 0);
        assert_eq!(laplacian(&ramp).get_pixel(5, 3).0[0], 0);
    }

    #[test]
    fn scaling_turns_responses_into_pictures() {
        let image = GrayImage::from_fn(8, 8, |x, _| Luma([if x < 4 { 0 } else { 200 }]));
        let gx = sobel_x(&image);
        assert_eq!(scale_abs(&gx).get_pixel(4, 4).0[0], 255);
        assert_eq!(normalize_abs(&gx).get_pixel(4, 4).0[0], 255);
        assert_eq!(normalize_abs(&gx).get_pixel(0, 0).0[0], 0);
        let flat = GrayImage::from_pixel(4, 4, Luma([50]));
        assert!(normalize_abs(&laplacian(&flat)).iter().all(|v| *v == 0));
    }

    #[rstest]
    fn banded_sobel_x_and_its_scaling_equal_the_direct_kernel(
        #[values(1, 2, 3, 4, 17, 18, 33, 34, 35, 66)] w: u32,
        #[values(1, 2, 3, 40)] h: u32,
    ) {
        let image = noise(w, h, 13);
        let want = direct(&image, [-1, 0, 1, -2, 0, 2, -1, 0, 1]);
        let bytes: Vec<u8> = want
            .iter()
            .map(|v| v.unsigned_abs().min(255) as u8)
            .collect();
        for min in [0, usize::MAX] {
            let got = with_min_elements(min, || sobel_x(&image));
            assert_eq!(got.as_raw(), &want);
            assert_eq!(scale_abs(&got).into_raw(), bytes);
        }
    }

    #[rstest]
    fn banded_laplacians_equal_the_direct_kernel(
        #[values(1, 2, 3, 4, 17, 66)] w: u32,
        #[values(1, 2, 3, 40)] h: u32,
    ) {
        let image = noise(w, h, 7);
        let want = direct(&image, [0, 1, 0, 1, -4, 1, 0, 1, 0]);
        assert_eq!(with_min_elements(0, || laplacian(&image)).into_raw(), want);
        assert_eq!(
            with_min_elements(usize::MAX, || laplacian(&image)).into_raw(),
            want
        );
    }

    /// `|v| * 255 / strongest` in integers, for every magnitude an `i16` can have.
    #[rstest]
    #[case(1)]
    #[case(2)]
    #[case(7)]
    #[case(254)]
    #[case(1019)]
    #[case(1020)]
    #[case(32_767)]
    #[case(32_768)]
    fn normalizing_rounds_down_like_the_integer_formula(#[case] strongest: i32) {
        let values: Vec<i16> = (-strongest..=strongest.min(32_767))
            .map(|v| v as i16)
            .collect();
        let response = Response::from_raw(values.len() as u32, 1, values.clone()).unwrap();
        let tall = Response::from_raw(1, values.len() as u32, values.clone()).unwrap();
        let want: Vec<u8> = values
            .iter()
            .map(|v| (u32::from(v.unsigned_abs()) * 255 / strongest as u32) as u8)
            .collect();
        assert_eq!(normalize_abs(&response).into_raw(), want);
        assert_eq!(
            with_min_elements(0, || normalize_abs(&tall)).into_raw(),
            want
        );
    }

    #[test]
    fn empty_pictures_give_empty_responses() {
        let empty = GrayImage::new(0, 0);
        assert!(
            sobel_x(&empty).is_empty()
                && sobel_y(&empty).is_empty()
                && laplacian(&empty).is_empty()
                && normalize_abs(&laplacian(&GrayImage::new(0, 3))).is_empty()
        );
    }
}
