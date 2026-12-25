//! Image quality metrics for 8-bit grey images: mean squared error, PSNR and SSIM.

use std::ops::Range;

use image::GrayImage;

use crate::rows::map_row_bands;

/// Mean squared error, or `None` when the sizes differ or the pictures are empty. The squares are summed in
/// blocks small enough for 32-bit lanes (4096 x 255^2 < 2^32) and widened once per block.
#[must_use]
pub fn mse(a: &GrayImage, b: &GrayImage) -> Option<f64> {
    if a.dimensions() != b.dimensions() || a.as_raw().is_empty() {
        return None;
    }
    let total: u64 = a
        .as_raw()
        .chunks(4096)
        .zip(b.as_raw().chunks(4096))
        .map(|(x, y)| {
            let block: u32 = x
                .iter()
                .zip(y)
                .map(|(p, q)| u32::from(p.abs_diff(*q)).pow(2))
                .sum();
            u64::from(block)
        })
        .sum();
    Some(total as f64 / a.as_raw().len() as f64)
}

/// Peak signal-to-noise ratio in dB; identical pictures give 100, as OpenCV's tutorial caps it.
#[must_use]
pub fn psnr(a: &GrayImage, b: &GrayImage) -> Option<f64> {
    let error = mse(a, b)?;
    Some(if error < 1e-10 {
        100.0
    } else {
        10.0 * (255.0f64 * 255.0 / error).log10()
    })
}

/// Normalised 11-tap Gaussian (sigma 1.5) as `f32`.
fn kernel() -> [f32; 11] {
    let raw: [f32; 11] = std::array::from_fn(|i| {
        let d = i as f32 - 5.0;
        (-d * d / (2.0 * 1.5 * 1.5)).exp()
    });
    let total: f32 = raw.iter().sum();
    raw.map(|v| v / total)
}

/// Output rows that the threads share out at a time; a run of rows starts by blurring the ten rows above it.
const STRIP: usize = 32;
/// Cost of a pixel in the units of the threading threshold: five blurred planes and the maths are far dearer
/// than one output element.
const COST: usize = 8;
/// Values per step of the blur loops.
const WIDE: usize = 16;
/// Values per step of the structural similarity maths, and the number of partial sums of a row.
const LANES: usize = 8;
/// Taken from every pixel before blurring, so that the products stay small enough for `f32`.
const CENTRE: f32 = 128.0;

/// `out[i]` = the sum over `t` of `k[t] * taps[t][i]`. The kernel is symmetric, so taps `t` and `10 - t` are
/// added before their common weight. Each tap is at least as long as `out`.
#[inline]
fn weigh(taps: [&[f32]; 11], k: &[f32; 11], out: &mut [f32]) {
    let taps = taps.map(|tap| &tap[..out.len()]);
    let (chunks, rest) = out.as_chunks_mut::<WIDE>();
    let done = chunks.len() * WIDE;
    for (c, out) in chunks.iter_mut().enumerate() {
        let step = |t: usize| &taps[t][c * WIDE..][..WIDE];
        let mut sum = [0.0f32; WIDE];
        for (t, weight) in k.iter().take(5).enumerate() {
            let pairs = step(t).iter().zip(step(10 - t));
            sum.iter_mut()
                .zip(pairs)
                .for_each(|(s, (p, q))| *s += weight * (p + q));
        }
        sum.iter_mut()
            .zip(step(5))
            .for_each(|(s, v)| *s += k[5] * v);
        *out = sum;
    }
    for (i, out) in rest.iter_mut().enumerate() {
        let at = |t: usize| taps[t][done + i];
        *out = (0..5).fold(k[5] * at(5), |sum, t| sum + k[t] * (at(t) + at(10 - t)));
    }
}

/// The structural similarity of one window, from the blurred `x`, `y`, `x*x`, `y*y` and `x*y` of the pixels
/// less [`CENTRE`]. Variances and covariances do not change with the centre; the means get it back.
#[inline(always)]
fn similarity(ma: f32, mb: f32, aa: f32, bb: f32, ab: f32) -> f32 {
    const C1: f32 = (0.01 * 255.0) * (0.01 * 255.0);
    const C2: f32 = (0.03 * 255.0) * (0.03 * 255.0);
    let (va, vb, cov) = (aa - ma * ma, bb - mb * mb, ab - ma * mb);
    let (ma, mb) = (ma + CENTRE, mb + CENTRE);
    (2.0 * ma * mb + C1) * (2.0 * cov + C2) / ((ma * ma + mb * mb + C1) * (va + vb + C2))
}

/// The sum of the structural similarity of the windows of one row, from the five blurred planes, which lie one
/// after the other in `planes`. The partial sums make the order of the additions, and so the result, the same
/// on every run.
#[inline]
fn row_similarity(planes: &[f32]) -> f64 {
    let len = planes.len() / 5;
    let (ma, rest) = planes.split_at(len);
    let (mb, rest) = rest.split_at(len);
    let (aa, rest) = rest.split_at(len);
    let (bb, ab) = rest.split_at(len);
    let [ma, mb, aa, bb, ab] = [ma, mb, aa, bb, ab].map(<[f32]>::as_chunks::<LANES>);
    let mut sums = [0.0f64; LANES];
    let chunks = ma.0.iter().zip(mb.0).zip(aa.0).zip(bb.0).zip(ab.0);
    for ((((ma, mb), aa), bb), ab) in chunks {
        let values: [f32; LANES] =
            std::array::from_fn(|l| similarity(ma[l], mb[l], aa[l], bb[l], ab[l]));
        for (sum, value) in sums.iter_mut().zip(values) {
            *sum += f64::from(value);
        }
    }
    for i in 0..ma.1.len() {
        sums[0] += f64::from(similarity(ma.1[i], mb.1[i], aa.1[i], bb.1[i], ab.1[i]));
    }
    sums.iter().sum()
}

/// The row sums of [`row_similarity`] for the window rows `rows` (row 0 is centred on picture row 5). Keeps only
/// the last eleven horizontally blurred rows of each of the five planes.
fn window_rows(a: &[u8], b: &[u8], w: usize, rows: Range<usize>) -> Vec<f64> {
    let k = kernel();
    let inner = w - 10;
    let mut line = vec![0.0f32; 5 * w];
    let mut ring = vec![0.0f32; 11 * 5 * inner];
    let mut blurred = vec![0.0f32; 5 * inner];
    let mut sums = Vec::with_capacity(rows.len());
    for y in rows.start..rows.end + 10 {
        let (x_line, rest) = line.split_at_mut(w);
        let (y_line, rest) = rest.split_at_mut(w);
        let (xx_line, rest) = rest.split_at_mut(w);
        let (yy_line, xy_line) = rest.split_at_mut(w);
        let (p, q) = (&a[y * w..][..w], &b[y * w..][..w]);
        for i in 0..w {
            let (u, v) = (f32::from(p[i]) - CENTRE, f32::from(q[i]) - CENTRE);
            (x_line[i], y_line[i]) = (u, v);
            (xx_line[i], yy_line[i], xy_line[i]) = (u * u, v * v, u * v);
        }
        let slot = &mut ring[y % 11 * 5 * inner..][..5 * inner];
        for (src, out) in line.chunks_exact(w).zip(slot.chunks_exact_mut(inner)) {
            weigh(std::array::from_fn(|t| &src[t..]), &k, out);
        }
        let Some(top) = y.checked_sub(10).filter(|top| *top >= rows.start) else {
            continue;
        };
        for (p, out) in blurred.chunks_exact_mut(inner).enumerate() {
            let taps = std::array::from_fn(|t| &ring[((top + t) % 11 * 5 + p) * inner..]);
            weigh(taps, &k, out);
        }
        sums.push(row_similarity(&blurred));
    }
    sums
}

/// Mean structural similarity over 11x11 Gaussian windows (sigma 1.5) with the usual constants, over the
/// windows that fit inside the picture. `None` when the sizes differ; pictures smaller than 11 x 11 give 1.
///
/// The windows are computed in `f32` and summed in `f64`, row by row in a fixed order, so the value does not
/// depend on the number of threads.
#[must_use]
pub fn ssim(a: &GrayImage, b: &GrayImage) -> Option<f64> {
    if a.dimensions() != b.dimensions() {
        return None;
    }
    let (w, h) = (a.width() as usize, a.height() as usize);
    if w < 11 || h < 11 {
        return Some(1.0);
    }
    let rows = h - 10;
    let bands = map_row_bands(0..rows.div_ceil(STRIP), STRIP * w * COST, |strips| {
        let rows = strips.start * STRIP..(strips.end * STRIP).min(rows);
        window_rows(a.as_raw(), b.as_raw(), w, rows)
    });
    let total: f64 = bands.iter().flatten().sum();
    Some(total / ((w - 10) * rows) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blur::gaussian_blur;
    use crate::rows::with_min_elements;
    use crate::testing::noise;
    use image::Luma;
    use rstest::rstest;

    #[test]
    fn mse_and_psnr_follow_the_definition() {
        let (a, b) = (noise(40, 30, 1), noise(40, 30, 2));
        let direct: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(p, q)| f64::from(p.abs_diff(*q)).powi(2))
            .sum::<f64>()
            / 1200.0;
        assert!((mse(&a, &b).unwrap() - direct).abs() < 1e-9);
        assert!((psnr(&a, &b).unwrap() - 10.0 * (65025.0 / direct).log10()).abs() < 1e-9);
        assert_eq!(psnr(&a, &a), Some(100.0));
        assert!(
            mse(&a, &noise(41, 30, 1)).is_none()
                && mse(&GrayImage::new(0, 0), &GrayImage::new(0, 0)).is_none()
        );
        let big = GrayImage::from_pixel(300, 300, Luma([255]));
        assert_eq!(mse(&big, &GrayImage::new(300, 300)), Some(65025.0));
    }

    #[test]
    fn ssim_is_one_for_equal_pictures_and_drops_with_degradation() {
        let photo = GrayImage::from_fn(64, 48, |x, y| {
            Luma([
                ((x * 5 + y * 3) % 200 + u32::from(noise(64, 48, 7).get_pixel(x, y).0[0]) / 8)
                    as u8,
            ])
        });
        assert!((ssim(&photo, &photo).unwrap() - 1.0).abs() < 1e-6);
        let soft = ssim(&photo, &gaussian_blur(&photo, 1.0)).unwrap();
        let softer = ssim(&photo, &gaussian_blur(&photo, 3.0)).unwrap();
        assert!(
            1.0 > soft && soft > softer && softer > 0.0,
            "{soft} {softer}"
        );
    }

    /// The definition computed in `f64` with whole planes: the sigma 1.5 window applied across then down, the
    /// maths window by window.
    fn ssim_exact(a: &GrayImage, b: &GrayImage) -> f64 {
        let (w, h) = (a.width() as usize, a.height() as usize);
        let raw: [f64; 11] = std::array::from_fn(|i| (-(i as f64 - 5.0).powi(2) / 4.5).exp());
        let k = raw.map(|v| v / raw.iter().sum::<f64>());
        let taps = |at: &dyn Fn(usize) -> f64| (0..11).map(|t| k[t] * at(t)).sum::<f64>();
        let blur = |f: fn(f64, f64) -> f64| {
            let plane: Vec<f64> = a
                .as_raw()
                .iter()
                .zip(b.as_raw())
                .map(|(p, q)| f(f64::from(*p), f64::from(*q)))
                .collect();
            let across: Vec<f64> = plane
                .chunks_exact(w)
                .flat_map(|row| (0..w - 10).map(move |x| (x, row)))
                .map(|(x, row)| taps(&|t| row[x + t]))
                .collect();
            (0..(h - 10) * (w - 10))
                .map(|i| taps(&|t| across[i + t * (w - 10)]))
                .collect::<Vec<_>>()
        };
        let planes = [
            blur(|p, _| p),
            blur(|_, q| q),
            blur(|p, _| p * p),
            blur(|_, q| q * q),
            blur(|p, q| p * q),
        ];
        let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
        let total: f64 = (0..planes[0].len())
            .map(|i| {
                let [ma, mb, aa, bb, ab] = planes.each_ref().map(|p| p[i]);
                let (va, vb, cov) = (aa - ma * ma, bb - mb * mb, ab - ma * mb);
                (2.0 * ma * mb + c1) * (2.0 * cov + c2)
                    / ((ma * ma + mb * mb + c1) * (va + vb + c2))
            })
            .sum();
        total / planes[0].len() as f64
    }

    /// Widths around the vector steps (16 and 8 values) and heights around the strips of rows.
    #[rstest]
    #[case(11, 11)]
    #[case(12, 43)]
    #[case(18, 12)]
    #[case(26, 42)]
    #[case(27, 75)]
    #[case(59, 76)]
    #[case(203, 141)]
    fn ssim_follows_the_definition_on_one_thread_and_on_many(#[case] w: u32, #[case] h: u32) {
        let (a, b) = (noise(w, h, 5), noise(w, h, 6));
        let soft = gaussian_blur(&a, 0.8);
        // Flat bright windows are where `f32` variances lose the most.
        let flat = |offset: u8| {
            GrayImage::from_fn(w, h, |x, y| {
                Luma([(200 + (x + y) % 40) as u8 + a.get_pixel(x, y).0[0] % 4 + offset])
            })
        };
        for (a, other) in [(&a, &b), (&a, &soft), (&flat(0), &flat(6))] {
            let value = with_min_elements(usize::MAX, || ssim(a, other)).unwrap();
            let exact = ssim_exact(a, other);
            assert!(
                (value - exact).abs() < 1e-5,
                "{w}x{h}: {value} against {exact}"
            );
            assert_eq!(with_min_elements(0, || ssim(a, other)), Some(value));
            assert_eq!(ssim(a, a), Some(1.0), "{w}x{h}: a picture against itself");
        }
    }

    #[test]
    fn ssim_matches_a_direct_window_computation() {
        let (a, b) = (noise(24, 20, 3), noise(24, 20, 4));
        let k: Vec<f64> = kernel().iter().map(|v| f64::from(*v)).collect();
        let (c1, c2) = ((0.01f64 * 255.0).powi(2), (0.03f64 * 255.0).powi(2));
        let (mut total, mut count) = (0.0, 0);
        for y in 5..15 {
            for x in 5..19 {
                let (mut ma, mut mb, mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0, 0.0, 0.0);
                for j in 0..11 {
                    for i in 0..11 {
                        let wgt = k[i] * k[j];
                        let (p, q) = (
                            f64::from(a.get_pixel((x + i - 5) as u32, (y + j - 5) as u32).0[0]),
                            f64::from(b.get_pixel((x + i - 5) as u32, (y + j - 5) as u32).0[0]),
                        );
                        (ma, mb, aa, bb, ab) = (
                            ma + wgt * p,
                            mb + wgt * q,
                            aa + wgt * p * p,
                            bb + wgt * q * q,
                            ab + wgt * p * q,
                        );
                    }
                }
                let (va, vb, cov) = (aa - ma * ma, bb - mb * mb, ab - ma * mb);
                total += (2.0 * ma * mb + c1) * (2.0 * cov + c2)
                    / ((ma * ma + mb * mb + c1) * (va + vb + c2));
                count += 1;
            }
        }
        assert!((ssim(&a, &b).unwrap() - total / f64::from(count)).abs() < 1e-3);
        assert_eq!(
            ssim(&GrayImage::new(5, 5), &GrayImage::new(5, 5)),
            Some(1.0)
        );
        assert!(ssim(&a, &noise(24, 21, 4)).is_none());
    }
}
