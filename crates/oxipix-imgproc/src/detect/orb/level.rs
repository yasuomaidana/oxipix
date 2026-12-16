//! The scale pyramid and the number of keypoints each level may keep.

use super::OrbParams;
use crate::filter::pyramid::reflect_101;
use crate::geometry::resize::{ResizeCompat, resize};
use image::GrayImage;
use std::borrow::Cow;

/// One level of the pyramid: its pixels, its mask and its size relative to the input.
pub(super) struct Level<'a> {
    pub(super) image: Cow<'a, GrayImage>,
    mask: Option<GrayImage>,
    pub(super) scale: f32,
}

impl Level<'_> {
    /// Whether the mask lets a keypoint be at `(x, y)`.
    pub(super) fn allows(&self, x: u32, y: u32) -> bool {
        self.mask
            .as_ref()
            .is_none_or(|m| m.get_pixel(x, y).0[0] != 0)
    }

    /// The square of side `2 * radius + 1` around `(x, y)` of the mirrored level, as pixels from its top left
    /// corner on and the length of their rows. It is borrowed from the level when it lies inside, and copied
    /// into `buffer` otherwise.
    pub(super) fn square<'s>(
        &'s self,
        (x, y): (isize, isize),
        radius: usize,
        buffer: &'s mut Vec<u8>,
    ) -> (&'s [u8], usize) {
        let (w, h) = self.image.dimensions();
        let (r, side) = (radius as isize, 2 * radius + 1);
        if x >= r && y >= r && x < w as isize - r && y < h as isize - r {
            let start = (y - r) as usize * w as usize + (x - r) as usize;
            return (&self.image.as_raw()[start..], w as usize);
        }
        buffer.clear();
        for dy in -r..=r {
            buffer.extend((-r..=r).map(|dx| self.mirrored(x + dx, y + dy)));
        }
        (buffer, side)
    }

    /// The pixel at `(x, y)` of the level continued by its mirror images (`BORDER_REFLECT_101`).
    pub(super) fn mirrored(&self, x: isize, y: isize) -> u8 {
        let (w, h) = self.image.dimensions();
        let (x, y) = (reflect_101(x, w as usize), reflect_101(y, h as usize));
        self.image.as_raw()[y * w as usize + x]
    }
}

pub(super) struct Pyramid<'a> {
    pub(super) levels: Vec<Level<'a>>,
}

/// The size and scale of one level, and the level it is resized from.
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    /// Width in pixels; zero with the height when the level has no pixel.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Size of the input relative to the level.
    pub scale: f32,
    /// The level it is resized from: `None` for the input itself.
    pub source: Option<usize>,
}

/// The `levels` levels of a `width` x `height` picture. Level `first_level` is the picture itself; the levels up
/// to the one after it are resized from the picture, and each later level from the one before it.
pub(super) fn shapes((width, height): (u32, u32), params: &OrbParams, levels: u32) -> Vec<Shape> {
    let first = params.first_level;
    let factor = f64::from(params.scale_factor);
    let mut shapes: Vec<Shape> = Vec::with_capacity(levels as usize);
    for level in 0..levels {
        let scale = factor.powf(f64::from(level) - f64::from(first)) as f32;
        let inverse = 1.0f32 / scale;
        let side = |n: u32| (n as f32 * inverse).round_ties_even() as u32;
        let source = (level > first + 1).then(|| level as usize - 1);
        let (from_w, from_h) =
            source.map_or((width, height), |i| (shapes[i].width, shapes[i].height));
        let (width, height) = match (side(width), side(height)) {
            _ if level == first => (width, height),
            (w, h) if w == 0 || h == 0 || from_w == 0 || from_h == 0 => (0, 0),
            size => size,
        };
        shapes.push(Shape {
            width,
            height,
            scale,
            source,
        });
    }
    shapes
}

/// [`ResizeCompat::Exact`] to the size of `shape`; empty when that has no pixel.
fn shrink(image: &GrayImage, shape: &Shape) -> GrayImage {
    if shape.width == 0 {
        return GrayImage::new(0, 0);
    }
    resize(image, shape.width, shape.height, ResizeCompat::Exact)
}

/// The mask of every level: the input's made binary, resized along the pyramid, and above the first level only
/// its fully set pixels kept.
pub(super) fn masks(mask: &GrayImage, shapes: &[Shape], first: u32) -> Vec<GrayImage> {
    let mut binary = mask.clone();
    binary
        .iter_mut()
        .for_each(|v| *v = if *v == 0 { 0 } else { 255 });
    let mut masks: Vec<GrayImage> = Vec::with_capacity(shapes.len());
    for (level, shape) in shapes.iter().enumerate() {
        if level == first as usize {
            masks.push(binary.clone());
            continue;
        }
        let mut next = shrink(shape.source.map_or(&binary, |i| &masks[i]), shape);
        if level > first as usize {
            next.iter_mut()
                .for_each(|v| *v = if *v > 254 { *v } else { 0 });
        }
        masks.push(next);
    }
    masks
}

impl<'a> Pyramid<'a> {
    /// The `levels` levels of `image` and of `mask`, as [`shapes`] lays them out.
    pub(super) fn new(
        image: &'a GrayImage,
        mask: Option<&GrayImage>,
        params: &OrbParams,
        levels: u32,
    ) -> Self {
        let shapes = shapes(image.dimensions(), params, levels);
        let first = params.first_level;
        let masks = mask.map(|m| masks(m, &shapes, first));
        let mut masks = masks.map(Vec::into_iter);
        let mut built: Vec<Level<'a>> = Vec::with_capacity(shapes.len());
        for (level, shape) in shapes.iter().enumerate() {
            let pixels = if level == first as usize {
                Cow::Borrowed(image)
            } else {
                let source = shape.source.map_or(image, |i| &*built[i].image);
                Cow::Owned(shrink(source, shape))
            };
            built.push(Level {
                image: pixels,
                mask: masks.as_mut().and_then(Iterator::next),
                scale: shape.scale,
            });
        }
        Self { levels: built }
    }
}

/// How many keypoints each level may keep: a geometric series over the levels, the last taking what is left.
pub(super) fn budgets(params: &OrbParams) -> Vec<usize> {
    let levels = params.n_levels;
    let factor = (1.0 / f64::from(params.scale_factor)) as f32;
    let all = params.n_features as f32;
    let mut wanted =
        all * (1.0 - factor) / (1.0 - f64::from(factor).powf(f64::from(levels)) as f32);
    let mut budgets: Vec<usize> = (1..levels)
        .map(|_| {
            let budget = wanted.round_ties_even() as usize;
            wanted *= factor;
            budget
        })
        .collect();
    let used: usize = budgets.iter().sum();
    budgets.push(params.n_features.saturating_sub(used));
    budgets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;

    fn params(levels: u32, first: u32) -> OrbParams {
        OrbParams {
            n_levels: levels,
            first_level: first,
            ..OrbParams::default()
        }
    }

    #[test]
    fn the_default_budgets_are_opencvs() {
        assert_eq!(
            budgets(&OrbParams::default()),
            [109, 90, 75, 63, 52, 44, 36, 31]
        );
        assert_eq!(budgets(&params(1, 0)), [500]);
    }

    #[test]
    fn levels_shrink_from_the_first_level_and_grow_below_it() {
        let image = noise(100, 60, 1);
        let sizes: Vec<_> = Pyramid::new(&image, None, &params(4, 2), 4)
            .levels
            .iter()
            .map(|l| l.image.dimensions())
            .collect();
        assert_eq!(sizes, [(144, 86), (120, 72), (100, 60), (83, 50)]);
    }

    #[test]
    fn a_square_is_the_same_borrowed_or_mirrored() {
        let image = noise(30, 20, 2);
        let level = &Pyramid::new(&image, None, &params(1, 0), 1).levels[0];
        let mut buffer = Vec::new();
        for at in [
            (10, 8),
            (3, 3),
            (26, 16),
            (2, 8),
            (10, 17),
            (0, 0),
            (40, -7),
        ] {
            let (pixels, stride) = level.square(at, 3, &mut buffer);
            for (j, i) in (0..7).flat_map(|j| (0..7).map(move |i| (j, i))) {
                let want = level.mirrored(at.0 + i as isize - 3, at.1 + j as isize - 3);
                assert_eq!(pixels[j * stride + i], want, "{at:?}");
            }
        }
    }

    #[test]
    fn a_picture_too_small_for_a_level_leaves_it_empty() {
        let image = noise(2, 2, 1);
        let pyramid = Pyramid::new(&image, None, &params(12, 0), 12);
        assert!(pyramid.levels[11].image.is_empty());
    }

    #[test]
    fn a_mask_follows_the_pyramid_and_mirroring_reads_outside() {
        let image = noise(100, 60, 1);
        let mask = GrayImage::from_fn(100, 60, |x, _| image::Luma([u8::from(x < 50)]));
        let pyramid = Pyramid::new(&image, Some(&mask), &params(3, 1), 3);
        assert!(pyramid.levels[2].allows(10, 10));
        assert!(!pyramid.levels[2].allows(60, 10));
        assert!(pyramid.levels[0].allows(10, 10));
        let level = &pyramid.levels[1];
        assert_eq!(level.mirrored(-2, -1), level.image.get_pixel(2, 1).0[0]);
    }
}
