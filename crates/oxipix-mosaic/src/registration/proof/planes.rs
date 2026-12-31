//! The parts of two strips that can overlap, as pictures whose rows are the lines across the stitching axis.

use super::search::Place;
use super::{Measured, OverlapAxis};
use image::{GrayImage, RgbaImage, imageops};
use oxipix_core::rows::for_each_shared_band;
use oxipix_imgproc::blur::box_blur;
use oxipix_imgproc::resize::resize_area;

/// Radius of the mean that evens out the noise of a pixel, and of the surroundings that count as paper.
const FINE: u32 = 1;
const BROAD: u32 = 12;
/// Difference from its surroundings, in grey levels, that print has somewhere. Noise stays below it.
const PRINT: i16 = 16;
/// Part of the most that the strips have in common on a line from which a line counts as printed.
const PRINTED: f64 = 0.05;
/// Lines before and behind one that it has to differ from to count as printed.
const NEAR: usize = 6;
/// Pixels from which reading them is shared between threads.
const PARALLEL_FROM: usize = 1 << 17;

/// How far every pixel is from the mean of its surroundings, row after row.
pub(super) struct Relief {
    pub(super) values: Vec<i16>,
    pub(super) width: usize,
}

impl Relief {
    /// `fine` evens out noise first.
    pub(super) fn new(picture: &GrayImage, fine: u32, broad: u32) -> Self {
        let (near, far) = (box_blur(picture, fine), box_blur(picture, broad));
        let values = near.as_raw().iter().zip(far.as_raw());
        Self {
            values: values.map(|(n, f)| i16::from(*n) - i16::from(*f)).collect(),
            width: picture.width() as usize,
        }
    }

    pub(super) fn height(&self) -> usize {
        self.values.len() / self.width
    }

    pub(super) fn row(&self, y: usize) -> &[i16] {
        &self.values[y * self.width..][..self.width]
    }

    /// What each row has that the rows around it do not have. An edge along the axis, such as the side of the paper on a
    /// table, has nothing here, also when it is slanted.
    fn changes(&self) -> impl Iterator<Item = Vec<i16>> {
        let mut sums = vec![0i32; self.width];
        let mut around = 0..0;
        (0..self.height()).map(move |y| {
            let next = y.saturating_sub(NEAR)..(y + NEAR + 1).min(self.height());
            for row in around.end..next.end {
                sums.iter_mut()
                    .zip(self.row(row))
                    .for_each(|(s, v)| *s += i32::from(*v));
            }
            for row in around.start..next.start {
                sums.iter_mut()
                    .zip(self.row(row))
                    .for_each(|(s, v)| *s -= i32::from(*v));
            }
            around = next;
            let count = around.len() as i32;
            let change = |(v, sum): (&i16, &i32)| *v - (sum / count) as i16;
            self.row(y).iter().zip(&sums).map(change).collect()
        })
    }

    pub(super) fn rows(&self) -> impl Iterator<Item = &[i16]> {
        self.values.chunks_exact(self.width)
    }

    /// Whether there is print somewhere.
    pub(super) fn has_print(&self) -> bool {
        self.values.iter().any(|v| v.abs() >= PRINT)
    }
}

/// The sum of the products of two rows of differences between grey levels.
pub(super) fn dot(a: &[i16], b: &[i16]) -> i64 {
    // 2^14 products of at most 255 * 255 stay below 2^31.
    let blocks = a.chunks(1 << 14).zip(b.chunks(1 << 14));
    let sum = |(a, b): (&[i16], &[i16])| -> i32 {
        let products = a.iter().zip(b).map(|(a, b)| i32::from(*a) * i32::from(*b));
        products.sum()
    };
    blocks.map(|block| i64::from(sum(block))).sum()
}

/// The last lines of the first strip and the first lines of the second one, equally many.
pub(super) struct Strips {
    pub(super) a: GrayImage,
    pub(super) b: GrayImage,
}

impl Strips {
    pub(super) fn new(
        (img_a, img_b): (&RgbaImage, &RgbaImage),
        axis: OverlapAxis,
        most: u32,
        cross: u32,
    ) -> Self {
        let extent = match axis {
            OverlapAxis::Vertical => img_a.height(),
            OverlapAxis::Horizontal => img_a.width(),
        };
        Self {
            a: lines(img_a, axis, extent - most, (cross, most)),
            b: lines(img_b, axis, 0, (cross, most)),
        }
    }

    /// Both strips `factor` times smaller, without the lines and columns that do not fill a pixel. The edges at which the
    /// second strip begins and the first one ends stay in place.
    pub(super) fn reduced(&self, factor: u32) -> Self {
        let (w, h) = (self.a.width() / factor, self.a.height() / factor);
        let reduce = |picture: &GrayImage, top: u32| {
            let part = imageops::crop_imm(picture, 0, top, w * factor, h * factor).to_image();
            resize_area(&part, w, h)
        };
        Self {
            a: reduce(&self.a, self.a.height() - h * factor),
            b: reduce(&self.b, 0),
        }
    }

    pub(super) fn reliefs(&self, factor: u32) -> (Relief, Relief) {
        let (fine, broad) = (FINE / factor, (BROAD / factor).max(3));
        (
            Relief::new(&self.a, fine, broad),
            Relief::new(&self.b, fine, broad),
        )
    }

    /// Compares the strips at `place`, line by line. Only the overlap itself is looked at, so what surrounds it on one of
    /// the strips changes nothing, and equal overlaps are equal.
    pub(super) fn measure(&self, place: Place) -> Measured {
        let (left_a, left_b) = place.columns();
        let size = (
            self.a.width() - place.drift.unsigned_abs() as u32,
            place.overlap,
        );
        let part = |picture: &GrayImage, left: usize, top: u32| {
            let part = imageops::crop_imm(picture, left as u32, top, size.0, size.1);
            Relief::new(&part.to_image(), FINE, BROAD)
        };
        let a = part(&self.a, left_a, self.a.height() - place.overlap);
        let b = part(&self.b, left_b, 0);
        let (all, changes) = (
            compare(a.rows(), b.rows()),
            compare(a.changes(), b.changes()),
        );
        let least = PRINTED * all.shared.iter().copied().max().unwrap_or_default() as f64;
        let is_printed = |(all, change): (&i64, &i64)| *all.min(change) as f64 > least;
        let printed: Vec<bool> = all
            .shared
            .iter()
            .zip(&changes.shared)
            .map(is_printed)
            .collect();
        let lines = printed.iter().filter(|line| **line).count() as u32;
        Measured {
            place,
            // An edge along the axis can be stronger than the print beside it, which has to be alike too.
            likeness: match lines {
                0 => all.correlation(),
                _ => all.correlation().min(changes.correlation()),
            },
            printed: lines,
            rows: printed.chunk_by(|a, b| a == b).filter(|run| run[0]).count() as u32,
        }
    }
}

/// What two pictures have in common on each line, and the energy of each.
struct Comparison {
    shared: Vec<i64>,
    energies: (i64, i64),
}

fn compare<Row: AsRef<[i16]>>(
    a: impl Iterator<Item = Row>,
    b: impl Iterator<Item = Row>,
) -> Comparison {
    let mut energies = (0, 0);
    let shared = a.zip(b).map(|(a, b)| {
        let (a, b) = (a.as_ref(), b.as_ref());
        energies.0 += dot(a, a);
        energies.1 += dot(b, b);
        dot(a, b)
    });
    let shared = shared.collect();
    Comparison { shared, energies }
}

impl Comparison {
    fn correlation(&self) -> f64 {
        let norm = (self.energies.0 as f64 * self.energies.1 as f64).sqrt();
        self.shared.iter().sum::<i64>() as f64 / norm.max(1.0)
    }
}

/// The mean of red, green and blue, rounded down.
fn brightness(pixel: [u8; 4]) -> u8 {
    let sum = u32::from(pixel[0]) + u32::from(pixel[1]) + u32::from(pixel[2]);
    // A third of up to 765, exactly.
    ((sum * 21_846) >> 16) as u8
}

/// The brightness of `count` lines of `img` from line `first` on, each over the first `cross` pixels. Columns become rows.
fn lines(img: &RgbaImage, axis: OverlapAxis, first: u32, (cross, count): (u32, u32)) -> GrayImage {
    let (stride, first, len) = (img.width() as usize, first as usize, cross as usize);
    let pixels = img.as_raw().as_chunks::<4>().0;
    let mut out = vec![0u8; len * count as usize];
    for_each_shared_band(PARALLEL_FROM, &mut out, len, |start, band| match axis {
        OverlapAxis::Vertical => {
            let rows = pixels[(first + start) * stride..].chunks_exact(stride);
            for (line, row) in band.chunks_exact_mut(len).zip(rows) {
                write_brightness(line.iter_mut(), row);
            }
        }
        OverlapAxis::Horizontal => {
            for (across, row) in pixels.chunks_exact(stride).take(len).enumerate() {
                let column = band.iter_mut().skip(across).step_by(len);
                write_brightness(column, &row[first + start..]);
            }
        }
    });
    GrayImage::from_raw(cross, count, out).expect("one byte per pixel")
}

fn write_brightness<'a>(values: impl Iterator<Item = &'a mut u8>, pixels: &[[u8; 4]]) {
    for (value, pixel) in values.zip(pixels) {
        *value = brightness(*pixel);
    }
}
