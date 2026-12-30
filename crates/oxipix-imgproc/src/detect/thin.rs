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

/// Growth of the distance from one pixel to the next that is too steep for a bar that widens: about 1 at the end of an
/// upright stub, less than 0.5 where a bar widens by 1 pixel in 2.
const RISE: f32 = 0.75;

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
    /// Width in pixels, between pixel centres: `2 * d - 1`, where `d` is the distance from [`location`](Self::location)
    /// to the nearest pixel on the other side of the edge. It is a measure for display, not a guarantee: see the limits
    /// in [`thin_regions`].
    ///
    /// An upright bar of `w` pixels has the width `w` if `w` is odd and `w - 1` if it is even.
    pub width: f32,
    /// The pixel `(x, y)` where the width was measured.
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
        let residue = Residue {
            side: self,
            size,
            labels: &labels,
            depth: &depth,
            away: &away,
            corner: counting_distance(width),
        };
        select(&stats, &residue.measures(stats.len()), options)
    }
}

/// A thin pixel counts if it is farther than this from every centre of a disc. The disc also misses the tip of a corner, up
/// to 0.21 widths deep if the corner is 90 degrees or more.
fn counting_distance(width: f32) -> f32 {
    width / 2.0 + width / 4.0 + 1.0
}

/// The pixels that no disc covers, in regions.
struct Residue<'a> {
    side: &'a Side,
    /// Size of the mask.
    size: (u32, u32),
    /// Region of every pixel of the mask, 0 for none.
    labels: &'a [u32],
    /// Distance from the other side, in the pixels of `side`.
    depth: &'a [f32],
    /// Distance from the nearest centre of a disc, in the pixels of `side`.
    away: &'a [f32],
    /// The [`counting_distance`].
    corner: f32,
}

impl Residue<'_> {
    /// The pixels of the regions in reading order, with the number of their region from 0 on.
    fn pixels(&self) -> impl Iterator<Item = ((u32, u32), usize)> {
        let (w, h) = self.size;
        let pixels = (0..h).flat_map(move |y| (0..w).map(move |x| (x, y)));
        let labelled = pixels.zip(self.labels).filter(|(_, label)| **label != 0);
        labelled.map(|(pixel, label)| (pixel, *label as usize - 1))
    }

    /// The neighbours of a pixel in its region. Regions never touch, so they are all its neighbours with a label.
    fn neighbours(&self, (x, y): (u32, u32)) -> impl Iterator<Item = (u32, u32)> {
        let (w, h) = self.size;
        let rows = y.saturating_sub(1)..(y + 2).min(h);
        let around =
            rows.flat_map(move |v| (x.saturating_sub(1)..(x + 2).min(w)).map(move |u| (u, v)));
        around.filter(move |(u, v)| {
            (*u, *v) != (x, y) && self.labels[*v as usize * w as usize + *u as usize] != 0
        })
    }

    fn depth(&self, (x, y): (u32, u32)) -> f32 {
        self.depth[self.side.index(x, y)]
    }

    fn counts(&self, (x, y): (u32, u32)) -> bool {
        self.away[self.side.index(x, y)] > self.corner
    }

    /// Measures the `regions` regions.
    fn measures(&self, regions: usize) -> Vec<Measure> {
        let mut measures = vec![Measure::default(); regions];
        for (pixel, region) in self.pixels() {
            let depth = self.depth(pixel);
            measures[region].whole.add(pixel, depth);
            if self.counts(pixel) {
                measures[region].counting.add(pixel, depth);
            }
        }
        for (pixel, region) in self.pixels() {
            let (measure, depth) = (&mut measures[region], self.depth(pixel));
            let top = measure.counting.depth;
            if self.counts(pixel) {
                measure.settled |= depth == top && self.neighbours(pixel).all(|n| self.counts(n));
            } else if top > 0.0 && depth > top + RISE {
                measure.rises |= self.neighbours(pixel).any(|n| self.counts(n));
            }
        }
        measures
    }
}

/// The largest distance from the other side among some pixels, 0 without any, and the first pixel at that distance.
#[derive(Clone, Copy, Default)]
struct Deepest {
    depth: f32,
    location: (u32, u32),
}

impl Deepest {
    fn add(&mut self, pixel: (u32, u32), depth: f32) {
        if depth > self.depth {
            (self.depth, self.location) = (depth, pixel);
        }
    }
}

/// What the width of a region is taken from.
///
/// Its counting pixels leave out the place where a thin bar widens into a thick part. In a short stub they are only the
/// pixels near its end, where the distance is still growing: then the whole region is measured.
#[derive(Clone, Copy, Default)]
struct Measure {
    counting: Deepest,
    whole: Deepest,
    /// A deepest counting pixel has only counting pixels around it.
    settled: bool,
    /// Next to a counting pixel the region is deeper by more than [`RISE`] than all counting pixels.
    rises: bool,
}

impl Measure {
    fn deepest(&self) -> Deepest {
        if self.settled && !self.rises {
            self.counting
        } else {
            self.whole
        }
    }
}

/// The regions that have a counting pixel and that `options` keeps, the thinnest first.
fn select(
    stats: &[ComponentStats],
    measures: &[Measure],
    options: &ThinOptions,
) -> Vec<ThinRegion> {
    let mut regions: Vec<ThinRegion> = stats
        .iter()
        .zip(measures)
        .filter(|(stats, measure)| measure.counting.depth > 0.0 && stats.area >= options.min_area)
        .map(|(stats, measure)| {
            let Deepest { depth, location } = measure.deepest();
            ThinRegion {
                width: 2.0 * depth - 1.0,
                location,
                area: stats.area,
                bbox: stats.bbox,
            }
        })
        .collect();
    regions.sort_by(|a, b| a.width.total_cmp(&b.width));
    regions.truncate(options.limit.unwrap_or(usize::MAX));
    regions
}

/// Finds the parts of a mask that are thinner than `width` pixels, and the gaps in its background that are.
///
/// Every non-zero pixel is foreground, and everything outside the picture is background. A part is thin if no disc
/// `width` pixels across that lies inside the shape covers it; thin pixels that touch, also diagonally, are one region.
///
/// Such a disc misses the tips of corners too. A thin pixel therefore counts only if its distance to the nearest place
/// where the centre of a disc fits, less half of `width`, is more than a quarter of `width` plus one pixel. A region
/// without a counting pixel is not reported. The width of a region is taken at its counting pixels, so a thick part that
/// a bar joins does not make it wider. If the distance to the edge is still growing where the counting pixels end, as in
/// a short stub, it is taken over the whole region.
///
/// The background is measured in a picture that is larger by three quarters of `width` plus one pixel on each side.
///
/// # Limits of the measure
///
/// - The widths are exact to about one pixel. An upright bar is reported if its [`ThinRegion::width`] is less than
///   `width`; for an even `width` that includes a bar of just that many pixels, which measures one less.
/// - Nothing is thinner than one pixel: a `width` up to 1 gives an empty report.
/// - A part that widens gradually can read too large, the more so the larger `width` is against the part: for a `width`
///   of 16 a bar of 3 pixels that widens by 1 pixel in 2 on each side reads 7.2, however long it is. A short straight part
///   beside a widening can read as large as the widening.
/// - A short part is not reported. An upright stub, or a notch closed at one end, up to about half of `width` wide is
///   reported from a length of about a quarter of `width` plus 3 pixels on; one nearly as wide as `width` has to be
///   longer (9 pixels for a `width` of 12, 16 for 24), and so has a bridge between two thick parts, or a gap open at both
///   ends (7, 7 and 11 pixels for a bridge of 3 pixels and a `width` of 6, 9 and 12).
/// - A short tilted stub can read low, by up to about half its width.
/// - A disc reads up to 2.5 pixels low, and one whose diameter is `width` or a pixel more may be reported.
/// - Corners of 90 degrees or more are not reported, tips of 45 degrees or less are; in between it depends on `width`.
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
    // The centre of a disc may be outside the frame, up to the distance at which a pixel starts to count.
    let border = counting_distance(width).ceil() as u32;
    let measure = |side: Side| side.regions(size, width, options);
    ThinReport {
        foreground: measure(Side::new(mask, true, 1)),
        background: measure(Side::new(mask, false, border)),
    }
}

#[cfg(test)]
mod tests;
