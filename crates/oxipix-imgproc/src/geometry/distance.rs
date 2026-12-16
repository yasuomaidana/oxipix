//! Distance transforms of a binary mask: for every non-zero pixel, the distance to the nearest zero pixel.
//!
//! The Euclidean transform is exact (Felzenszwalb and Huttenlocher's lower-envelope algorithm, two 1-D passes,
//! both threaded with `parallel`);
//! the city-block and chessboard transforms are two-pass chamfer sweeps. Mask pixels that are zero have
//! distance 0. A mask without a zero pixel has no distances: every value is a very large number.

mod euclidean;

use image::GrayImage;

pub use euclidean::{column_distances, euclidean, row_distances};

/// One chamfer sweep over `d` (row-major, `size = (width, height)`): each cell becomes the smaller of itself and
/// one more than its neighbours at `offsets`, visiting the cells in reading order or, if `reverse`, backwards.
fn sweep(d: &mut [u32], size: (usize, usize), offsets: &[(isize, isize)], reverse: bool) {
    let (w, h) = size;
    for n in 0..w * h {
        let i = if reverse { w * h - 1 - n } else { n };
        let (x, y) = ((i % w) as isize, (i / w) as isize);
        let neighbours = offsets.iter().filter_map(|(dx, dy)| {
            let (nx, ny) = (x + dx, y + dy);
            (nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize)
                .then(|| d[ny as usize * w + nx as usize] + 1)
        });
        if let Some(best) = neighbours.min() {
            d[i] = d[i].min(best);
        }
    }
}

/// Two-pass chamfer transform with unit steps; `diagonal` adds the diagonal neighbours (chessboard distance).
fn chamfer(mask: &GrayImage, diagonal: bool) -> Vec<f32> {
    let size = (mask.width() as usize, mask.height() as usize);
    let mut d: Vec<u32> = mask
        .as_raw()
        .iter()
        .map(|p| if *p == 0 { 0 } else { u32::MAX / 2 })
        .collect();
    let forward: &[(isize, isize)] = if diagonal {
        &[(-1, 0), (0, -1), (-1, -1), (1, -1)]
    } else {
        &[(-1, 0), (0, -1)]
    };
    let backward: Vec<(isize, isize)> = forward.iter().map(|(dx, dy)| (-dx, -dy)).collect();
    sweep(&mut d, size, forward, false);
    sweep(&mut d, size, &backward, true);
    d.iter().map(|v| *v as f32).collect()
}

/// City-block (L1) distance transform.
#[must_use]
pub fn city_block(mask: &GrayImage) -> Vec<f32> {
    chamfer(mask, false)
}

/// Chessboard (L-infinity) distance transform.
#[must_use]
pub fn chessboard(mask: &GrayImage) -> Vec<f32> {
    chamfer(mask, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::Luma;
    use rstest::rstest;

    /// A mask with scattered zero pixels, so most pixels are foreground.
    fn mask(w: u32, h: u32, seed: u32) -> GrayImage {
        let n = noise(w, h, seed);
        GrayImage::from_fn(w, h, |x, y| {
            Luma([if n.get_pixel(x, y).0[0] < 12 { 0 } else { 255 }])
        })
    }

    /// Brute-force distance from every pixel to the nearest zero pixel under `metric`.
    fn brute(mask: &GrayImage, metric: impl Fn(f32, f32) -> f32) -> Vec<f32> {
        let zeros: Vec<(f32, f32)> = mask
            .enumerate_pixels()
            .filter(|(_, _, p)| p.0[0] == 0)
            .map(|(x, y, _)| (x as f32, y as f32))
            .collect();
        mask.enumerate_pixels()
            .map(|(x, y, _)| {
                zeros
                    .iter()
                    .map(|(a, b)| metric((x as f32 - a).abs(), (y as f32 - b).abs()))
                    .fold(f32::INFINITY, f32::min)
            })
            .collect()
    }

    #[rstest]
    #[case(23, 17, 1)]
    #[case(40, 9, 2)]
    #[case(1, 6, 3)]
    fn every_transform_equals_the_brute_force_distance(
        #[case] w: u32,
        #[case] h: u32,
        #[case] seed: u32,
    ) {
        let m = mask(w, h, seed);
        if !m.contains(&0) {
            return;
        }
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-3);
        assert!(close(
            &euclidean(&m),
            &brute(&m, |dx, dy| (dx * dx + dy * dy).sqrt())
        ));
        assert!(close(&city_block(&m), &brute(&m, |dx, dy| dx + dy)));
        assert!(close(&chessboard(&m), &brute(&m, f32::max)));
    }

    /// The exact transform by brute force: the square root of the smallest integer squared distance.
    fn exact(mask: &GrayImage) -> Vec<u32> {
        brute(mask, |dx, dy| dx * dx + dy * dy)
            .iter()
            .map(|d| d.min(1e20).sqrt().to_bits())
            .collect()
    }

    /// Masks that stress the row blocks of the column pass: taller than several blocks, with columns that
    /// have no zero, zeros only at one end, long foreground runs and no zero at all.
    fn awkward(w: u32, h: u32, shape: u32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| {
            let zero = match shape {
                0 => (x, y) == (0, 0),
                1 => (x, y) == (w - 1, h - 1),
                2 => y == h / 2 && x % 7 == 3,
                3 => x == w / 3,
                4 => (x * 31 + y * 17) % 97 < 40,
                5 => (x / 9 + y / 9) % 2 == 0,
                _ => false,
            };
            Luma([if zero { 0 } else { 1 + (x % 200) as u8 }])
        })
    }

    #[rstest]
    fn euclidean_is_bit_exact_on_one_thread_and_on_many(
        #[values((1, 1), (1, 70), (70, 1), (37, 16), (33, 17), (21, 100), (130, 49))] size: (
            u32,
            u32,
        ),
        #[values(0, 1, 2, 3, 4, 5, 6)] shape: u32,
    ) {
        let m = awkward(size.0, size.1, shape);
        for min in [0, usize::MAX] {
            let got = crate::rows::with_min_elements(min, || euclidean(&m));
            assert_eq!(
                got.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                exact(&m)
            );
        }
    }

    #[rstest]
    fn the_two_passes_compose_to_the_euclidean_transform(
        #[values((1, 1), (33, 40), (7, 0), (0, 7))] size: (u32, u32),
        #[values(0, 2, 6)] shape: u32,
    ) {
        let m = awkward(size.0, size.1, shape);
        let mut values = column_distances(&m);
        values
            .chunks_exact_mut((size.0 as usize).max(1))
            .for_each(row_distances);
        assert_eq!(values, euclidean(&m));
    }

    #[test]
    fn a_mask_without_background_is_infinitely_far_and_empty_masks_are_empty() {
        assert!(
            euclidean(&GrayImage::from_pixel(4, 4, Luma([255])))
                .iter()
                .all(|d| *d > 1e9)
        );
        assert!(euclidean(&GrayImage::new(0, 0)).is_empty());
        assert!(city_block(&GrayImage::new(0, 0)).is_empty());
    }
}
