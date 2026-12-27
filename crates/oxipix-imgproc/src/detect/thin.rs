//! Regions of a binary mask that are thinner than a given width, and the gaps in its background that are.
//!
//! A part of a shape is thin when no disc of that width covers it from inside the shape: it is what a morphological
//! opening with the disc takes away. The disc is not a window but comes from the exact Euclidean distance transform:
//! its centre may be on every pixel that is farther than the radius from the other side of the edge, and it covers the
//! pixels within the radius of its centre. The background is measured in the same way.
//!
//! Everything outside the picture is background. A shape is cut off at the frame, and the background between a shape
//! and the frame is open, not a gap.

use super::components::{ComponentStats, Connectivity, connected_components_with_stats};
use crate::distance::euclidean;
use image::{GrayImage, Luma};

/// Largest width [`thin_regions`] accepts.
const MAX_WIDTH: f32 = 65_536.0;

/// Which regions [`thin_regions`] reports; the default is all of them. The options apply to the foreground and to the
/// background separately, in the order of the fields.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThinOptions {
    /// Pixels closer than this to the frame are ignored: 1 ignores the outermost rows and columns. A region that
    /// crosses this line is measured on the pixels that are left.
    pub margin: u32,
    /// Regions with fewer pixels than this are left out.
    pub min_area: u32,
    /// Report only this many regions, the thinnest ones. `None` reports all.
    pub limit: Option<usize>,
}

/// A connected part (diagonal neighbours included) of a mask or of its background that is thinner than the width asked
/// for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThinRegion {
    /// Width in pixels: `2 * d - 1`, where `d` is the largest distance from a counting pixel of the region to the nearest
    /// pixel on the other side of the edge, between pixel centres. A pixel counts if it is more than a quarter of the
    /// width asked for plus one pixel away from every disc that fits, so the place where a thin bar widens into a thick
    /// part does not make the bar wider.
    ///
    /// An upright bar of `w` pixels has the width `w` if `w` is odd and `w - 1` if it is even. A round spot with an even
    /// diameter measures up to 2.4 pixels less than its diameter, because no pixel lies at its centre. In a stub or
    /// notch that is hardly long enough to be reported only the pixels at its end count: it measures less than its width.
    pub width: f32,
    /// The counting pixel `(x, y)` at that distance, the first one in reading order.
    pub location: (u32, u32),
    /// Number of pixels.
    pub area: u32,
    /// Bounding box as `(left, top, width, height)` in pixels.
    pub bbox: (u32, u32, u32, u32),
}

/// What [`thin_regions`] found.
///
/// Both lists start with the smallest width, so their first entry holds the smallest width found and its location.
/// Regions of equal width are in the reading order of their first pixels.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ThinReport {
    /// Thin parts of the mask.
    pub foreground: Vec<ThinRegion>,
    /// Thin gaps between the shapes of the mask, and thin holes and notches in them.
    pub background: Vec<ThinRegion>,
}

/// One side of the edge of a mask, in a picture that is `border` pixels larger than the mask on each side.
struct Side {
    /// 1 on the side that is measured, 0 on the other one.
    shape: GrayImage,
    border: u32,
}

impl Side {
    /// The pixels of `mask` that are foreground (or that are not), with `border` pixels of background around them.
    fn new(mask: &GrayImage, foreground: bool, border: u32) -> Self {
        let (w, h) = mask.dimensions();
        let outside = Luma([u8::from(!foreground)]);
        let mut shape = GrayImage::from_pixel(w + 2 * border, h + 2 * border, outside);
        let row_len = shape.width() as usize;
        let rows = shape.chunks_exact_mut(row_len).skip(border as usize);
        for (out, row) in rows.zip(mask.chunks_exact(w as usize)) {
            for (out, value) in out[border as usize..].iter_mut().zip(row) {
                *out = u8::from((*value != 0) == foreground);
            }
        }
        Self { shape, border }
    }

    /// Index in `shape` of the pixel `(x, y)` of the mask.
    fn index(&self, x: u32, y: u32) -> usize {
        let row = (y + self.border) as usize * self.shape.width() as usize;
        row + (x + self.border) as usize
    }

    /// Distances of the pixels of `shape` to the other side, and to the nearest centre of a disc that fits.
    fn distances(&self, radius: f32) -> (Vec<f32>, Vec<f32>) {
        let depth = euclidean(&self.shape);
        let mut centres = self.shape.clone();
        for (centre, depth) in centres.iter_mut().zip(&depth) {
            *centre = u8::from(*depth <= radius);
        }
        (depth, euclidean(&centres))
    }

    /// The thin regions of this side of a mask of the size `size`.
    fn regions(&self, size: (u32, u32), width: f32, options: &ThinOptions) -> Vec<ThinRegion> {
        let radius = width / 2.0;
        let (depth, away) = self.distances(radius);
        let (w, h) = size;
        let columns = options.margin..w.saturating_sub(options.margin);
        let rows = options.margin..h.saturating_sub(options.margin);
        let thin = GrayImage::from_fn(w, h, |x, y| {
            let i = self.index(x, y);
            let uncovered = depth[i] > 0.0 && away[i] > radius;
            Luma([u8::from(
                uncovered && columns.contains(&x) && rows.contains(&y),
            )])
        });
        let (labels, stats) = connected_components_with_stats(&thin, Connectivity::Eight);
        // The disc also misses the tip of a corner, up to 0.21 widths deep if the corner is 90 degrees or more.
        let corner = radius + width / 4.0 + 1.0;
        let mut deepest = vec![Deepest::default(); stats.len()];
        let pixels = (0..h).flat_map(|y| (0..w).map(move |x| (x, y)));
        for ((x, y), label) in pixels.zip(labels).filter(|(_, label)| *label != 0) {
            let i = self.index(x, y);
            if away[i] > corner {
                deepest[label as usize - 1].add((x, y), depth[i]);
            }
        }
        select(&stats, &deepest, options)
    }
}

/// The largest distance from the other side among the counting pixels of a region, 0 if it has none.
#[derive(Clone, Copy, Default)]
struct Deepest {
    depth: f32,
    /// The first pixel at `depth`.
    location: (u32, u32),
}

impl Deepest {
    fn add(&mut self, pixel: (u32, u32), depth: f32) {
        if depth > self.depth {
            (self.depth, self.location) = (depth, pixel);
        }
    }
}

/// The regions that have a counting pixel and that `options` keeps, the thinnest first.
fn select(stats: &[ComponentStats], deepest: &[Deepest], options: &ThinOptions) -> Vec<ThinRegion> {
    let mut regions: Vec<ThinRegion> = stats
        .iter()
        .zip(deepest)
        .filter(|(stats, deepest)| deepest.depth > 0.0 && stats.area >= options.min_area)
        .map(|(stats, deepest)| ThinRegion {
            width: 2.0 * deepest.depth - 1.0,
            location: deepest.location,
            area: stats.area,
            bbox: stats.bbox,
        })
        .collect();
    regions.sort_by(|a, b| a.width.total_cmp(&b.width));
    regions.truncate(options.limit.unwrap_or(usize::MAX));
    regions
}

/// Finds the parts of a mask that are thinner than `width` pixels, and the gaps in its background that are.
///
/// Every non-zero pixel is foreground, and everything outside the picture is background. A part is thin if no disc
/// `width` pixels across that lies inside the shape covers it. Such a disc misses the tips of corners too: a tip is
/// reported if it reaches more than a quarter of `width` plus one pixel away from the disc, which that of a corner of 90
/// degrees or more does not, and that of a corner of 30 degrees does. For the same reason a thin bridge between two thick
/// parts, or a gap that is open at both ends, is reported only if it is longer than about half of `width` plus two pixels.
///
/// The widths are exact to about one pixel. An upright bar is reported if its [`ThinRegion::width`] is less than
/// `width`; for an even `width` that includes a bar of just that many pixels, which measures one less. A round spot one
/// pixel wider than `width` may be reported as well. Nothing is thinner than one pixel: a `width` up to 1 gives an empty
/// report.
///
/// The background is measured in a picture that is larger by half of `width` on each side.
///
/// # Panics
///
/// If `width` is not above 0 and at most 65536.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::thin::{ThinOptions, thin_regions};
///
/// // Two squares of 20 pixels joined by a bridge 3 pixels high; the right one has a slit 5 pixels wide.
/// let mask = GrayImage::from_fn(72, 40, |x, y| {
///     let square = (10..30).contains(&x) || (42..62).contains(&x);
///     let bridge = (30..42).contains(&x) && (18..21).contains(&y);
///     let slit = (52..57).contains(&x) && y < 24;
///     Luma([if bridge || (square && !slit && (10..30).contains(&y)) { 255 } else { 0 }])
/// });
/// let report = thin_regions(&mask, 6.0, &ThinOptions::default());
///
/// // The discs in the squares reach one column into the bridge, which is 12 pixels long.
/// let bridge = report.foreground[0];
/// assert_eq!((bridge.width, bridge.area), (3.0, 30));
/// assert_eq!(bridge.bbox, (31, 18, 10, 3));
///
/// let slit = report.background[0];
/// assert_eq!((slit.width, slit.location.0), (5.0, 54));
///
/// // Neither is thinner than 3 pixels.
/// let report = thin_regions(&mask, 3.0, &ThinOptions::default());
/// assert!(report.foreground.is_empty() && report.background.is_empty());
/// ```
#[must_use]
pub fn thin_regions(mask: &GrayImage, width: f32, options: &ThinOptions) -> ThinReport {
    assert!(
        width > 0.0 && width <= MAX_WIDTH,
        "the width must be above 0 and at most 65536"
    );
    let size = mask.dimensions();
    if size.0 == 0 || size.1 == 0 {
        return ThinReport::default();
    }
    // A disc whose centre is outside the frame covers pixels inside it up to its radius away.
    let border = (width / 2.0).ceil() as u32;
    let measure = |side: Side| side.regions(size, width, options);
    ThinReport {
        foreground: measure(Side::new(mask, true, 1)),
        background: measure(Side::new(mask, false, border)),
    }
}

#[cfg(test)]
mod tests;
