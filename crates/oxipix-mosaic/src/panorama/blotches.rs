//! What a phone leaves of the noise of poor light: it smooths the noise into blotches, which neighbouring pixels share
//! like print. Print must stand out from the blotches of the blank paper around it.

use super::blocks::{Block, window};
use super::survey::FAINT;
use image::GrayImage;

/// Print has at least this many times as much in common as the usual blank square near by.
const ABOVE_BLOTCHES: f32 = 2.0;
/// Side of the parts of a frame in which its blank paper is looked for, and of the squares looked at.
const PART: usize = 128;
const SQUARE: usize = 16;
/// With fewer blank squares than this in a part its blotches are not known.
const FEW: usize = 8;

/// How much neighbouring pixels have in common in blank paper, for each part of a frame. It is not the same all over:
/// smoothed noise is strong on dim paper and next to nothing on a black table.
pub(super) struct Blotches {
    across: usize,
    /// The strongest in and next to each part, which may itself be full of print.
    parts: Vec<f32>,
}

impl Blotches {
    pub(super) fn new(picture: &GrayImage) -> Self {
        let parts = |side: u32| (side as usize / PART).max(1);
        let (across, down) = (parts(picture.width()), parts(picture.height()));
        let part = |i: usize| blotches(picture, i % across * PART, i / across * PART);
        let own: Vec<f32> = (0..across * down).map(part).collect();
        let near = |i: usize| {
            let (row, column) = (i / across, i % across);
            let rows = own.chunks_exact(across).skip(row.saturating_sub(1));
            rows.take(2 + row.min(1))
                .flat_map(|row| {
                    row.iter()
                        .skip(column.saturating_sub(1))
                        .take(2 + column.min(1))
                })
                .fold(0.0, |most: f32, v| most.max(*v))
        };
        Self {
            across,
            parts: (0..own.len()).map(near).collect(),
        }
    }

    /// What the faintest print near `(x, y)` has in common.
    pub(super) fn faintest_print(&self, (x, y): (f64, f64)) -> f32 {
        let part = |v: f64, parts: usize| (v.max(0.0) as usize / PART).min(parts - 1);
        let row = part(y, self.parts.len() / self.across);
        ABOVE_BLOTCHES * self.parts[row * self.across + part(x, self.across)]
    }
}

/// The usual blank square of the part of `picture` whose top left corner is `(left, top)`, or 0 if there are few.
fn blotches(picture: &GrayImage, left: usize, top: usize) -> f32 {
    let starts = |from: usize, end: u32| {
        let end = (from + PART).min(end as usize);
        (from..(end + 1).saturating_sub(SQUARE)).step_by(SQUARE)
    };
    let columns = || starts(left, picture.width());
    let squares = starts(top, picture.height()).flat_map(|y| columns().map(move |x| (x, y)));
    let together = squares.map(|(x, y)| {
        let pixels: Vec<u8> = window(picture, SQUARE, x, y).flatten().copied().collect();
        Block::new(&pixels).deviation(SQUARE).0
    });
    let mut blank: Vec<f32> = together.filter(|v| *v < FAINT).collect();
    blank.sort_by(f32::total_cmp);
    match blank.len() < FEW {
        true => 0.0,
        false => blank[blank.len() / 2],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use oxipix_core::testing::noise;
    use oxipix_imgproc::blur::gaussian_blur;
    use rstest::rstest;

    /// Smooth blotches left of 256, flat paper right of it, and stripes over all of the part from 128 on.
    fn page() -> GrayImage {
        let blotches = gaussian_blur(&noise(512, 384, 3), 3.0);
        GrayImage::from_fn(512, 384, |x, y| {
            let blotch = match x < 256 {
                true => (blotches.get_pixel(x, y).0[0] as i32 - 128) / 2,
                false => 0,
            };
            let print = (128..256).contains(&x) && (128..256).contains(&y) && x % 8 < 4;
            image::Luma([(if print { 60 } else { 200 } + blotch) as u8])
        })
    }

    #[rstest]
    #[case::among_blotches((60.0, 60.0), true)]
    #[case::in_print_among_blotches((190.0, 190.0), true)]
    #[case::on_flat_paper((450.0, 190.0), false)]
    #[case::before_the_frame((-90.0, -5.0), true)]
    #[case::behind_it((9000.0, 9000.0), false)]
    fn the_faintest_print_stands_out_from_the_paper_around_it(
        #[case] place: (f64, f64),
        #[case] blotched: bool,
    ) {
        let found = Blotches::new(&page()).faintest_print(place);
        assert_eq!(found > 4.0, blotched, "{found}");
        assert!(found < ABOVE_BLOTCHES * FAINT);
    }

    #[test]
    fn a_picture_without_blank_paper_has_no_known_blotches() {
        for (w, h) in [(300, 200), (9, 9)] {
            let blotches = Blotches::new(&noise(w, h, 1));
            let all: Vec<f32> = blotches.parts.clone();
            assert!(all.iter().all(|v| *v < FAINT), "{all:?}");
        }
        assert_eq!(
            Blotches::new(&GrayImage::new(9, 9)).faintest_print((4.0, 4.0)),
            0.0
        );
    }
}
