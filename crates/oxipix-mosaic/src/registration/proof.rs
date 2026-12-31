//! The overlap of two strips together with the proof for it, or the reason why there is none.
//!
//! The measure is the normalised cross-correlation of OpenCV's `TM_CCOEFF_NORMED` (`modules/imgproc/src/templmatch.cpp`)
//! with one change: the mean that is taken away from a pixel is the one of its surroundings and not that of the whole
//! overlap. Pages have margins and columns at the same places, so whole pages that have nothing in common still
//! correlate at 0.8; without the broad shapes they correlate at 0.2, and only the same print is alike.
//!
//! What does not change along the axis, such as the side of the paper on a table, is alike at every overlap. It neither
//! counts as print nor hides that the print beside it differs.
//!
//! Every overlap and drift is compared on reduced strips. The best places are followed to full size, and those that
//! remain are measured there over every line. As in the confidence of OpenCV's `BestOf2NearestMatcher`
//! (`modules/stitching/src/matchers.cpp`), what counts is not only how well two pictures match but also how much of
//! them does.

mod planes;
mod search;
#[cfg(test)]
mod tests;

use super::OverlapAxis;
use image::RgbaImage;
use search::Place;
use thiserror::Error;

/// Correlation from which two strips show the same print. Measured on 51 pages and receipts: strips cut from one
/// page mostly have 0.8 and more, also in other light with noise of 8 levels; those of different pages at most 0.71.
const ALIKE: f64 = 0.78;
/// Another place fits as well when the best one leaves more than this part of what the other leaves unexplained,
const RIVAL: f64 = 0.7;
/// or when both explain all but this.
const EXACT: f64 = 1e-4;
/// Overlaps are equal, but for the rounding of the numbers, when they leave less than this.
const EQUAL: f64 = 1e-9;
/// The part of the best place's print that another one needs to count: a single row looks like many others.
const RIVAL_PRINT: f64 = 0.5;
/// Places nearer than this to each other are the same one.
const SAME_PLACE: i64 = 4;
/// Print has to stand on two rows at least, or to cover this part of the overlap.
const DENSE: f64 = 1.0 / 3.0;
/// Then it also needs more lines than one row has, or this likeness.
const ONE_ROW: u32 = 30;
const CLOSE: f64 = 0.9;

/// An overlap of two strips that [`find_strip_overlap`] found, and what speaks for it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct StripOverlap {
    /// Lines that the strips share: rows for [`OverlapAxis::Vertical`], columns for [`OverlapAxis::Horizontal`].
    pub overlap: u32,
    /// The shift across the axis to give the second strip so that its overlap lines up with that of the first.
    pub drift: i64,
    /// How alike the overlaps are, over all their lines: the normalised correlation of the print, 1 when it is the
    /// same. The brightness and the contrast of the strips do not matter.
    pub likeness: f64,
    /// Lines of the overlap on which both strips have the same print. Blank lines, and stripes along the axis, prove
    /// nothing.
    pub printed: u32,
    /// The likeness at the best *other* place that has at least half as much print or is more alike, 0 when there is none.
    pub runner_up: f64,
}

impl StripOverlap {
    /// One number for how much speaks for this overlap, to compare the two axes or several pairs: it grows with the
    /// print and with the likeness.
    ///
    /// It is the number of printed lines times `-ln(1 - likeness^2)`, the information that one strip holds about the
    /// other when both are normally distributed.
    #[must_use]
    pub fn strength(&self) -> f64 {
        strength(self.printed, self.likeness)
    }
}

fn strength(printed: u32, likeness: f64) -> f64 {
    f64::from(printed) * -(1.0 - likeness * likeness).max(EXACT).ln()
}

/// Why two strips, or two frames, were not joined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum OverlapRefusal {
    /// There is no overlap in the range, or the strips are too small to be compared.
    #[error("too small to be compared")]
    TooSmall,
    /// One of the strips has nothing printed where they could overlap.
    #[error("nothing is printed where they could overlap")]
    Blank,
    /// The pictures are not alike anywhere, or share less than two rows of print.
    #[error("no part of them shows the same")]
    NoOverlap,
    /// They fit together at more than one place, as with repeated rows, or stripes along the axis.
    #[error("they look the same at more than one offset")]
    Ambiguous,
}

/// Finds how far two consecutive strips overlap along `axis`, with the proof for it, or says why it cannot tell.
///
/// `img_b` continues `img_a` downwards ([`OverlapAxis::Vertical`]) or to the right ([`OverlapAxis::Horizontal`]).
/// Overlaps from `min_ratio` to `max_ratio` of the extent of `img_a` are tried, but none under 12 pixels, as in
/// [`super::detect_strip_overlap_zmad`]; the second strip may be shifted across the axis by up to a twentieth of the
/// common width. The strips must not be turned or scaled against each other; [`crate::stitch_panorama`] is for photos.
///
/// To find the axis, try both and take the larger [`StripOverlap::strength`]. The wrong axis is mostly refused.
///
/// # What it cannot tell
///
/// When the last printed rows of one strip and the first rows of the next one are the same, the pictures are those of a
/// true overlap, and are taken for one: two halves of a page that only touch, with the same goods or the same two
/// dashed lines on both sides of the cut. A single changed character in a large overlap goes unnoticed.
///
/// # Speed
///
/// The proof costs time. On scanned A4 pages this takes 1 to 5 times as long as `cv::matchTemplate` that looks for the top
/// strip only, and about 40 times as long as [`super::detect_strip_overlap_zmad`], which gives no proof. A faster search
/// is planned: <https://github.com/yasuomaidana/oxipix/issues/149>.
///
/// # Errors
///
/// - [`OverlapRefusal::TooSmall`] when the range holds no overlap;
/// - [`OverlapRefusal::Blank`] when one strip has no print in the range;
/// - [`OverlapRefusal::NoOverlap`] when the strips are not alike at any overlap, or only on a single row;
/// - [`OverlapRefusal::Ambiguous`] when another overlap or drift fits as well.
///
/// # Examples
///
/// ```
/// use image::{Rgba, RgbaImage};
/// use oxipix_mosaic::{OverlapAxis, OverlapRefusal, find_strip_overlap};
///
/// // A page with blocks of print, no two alike, cut into two parts that share 40 rows.
/// let page = RgbaImage::from_fn(200, 200, |x, y| {
///     let print = y % 10 < 6 && (x / 5 * 31 + y / 10 * 17 + x / 5 * (y / 10)) % 7 < 3;
///     Rgba(if print { [20, 20, 20, 255] } else { [250, 250, 250, 255] })
/// });
/// let part = |y| image::imageops::crop_imm(&page, 0, y, 200, 120).to_image();
/// let (top, bottom) = (part(0), part(80));
///
/// let found = find_strip_overlap(&top, &bottom, OverlapAxis::Vertical, 0.05, 0.6)?;
/// assert_eq!((found.overlap, found.drift), (40, 0));
/// assert!(found.likeness > 0.99);
///
/// let blank = RgbaImage::from_pixel(200, 120, Rgba([250, 250, 250, 255]));
/// let refused = find_strip_overlap(&top, &blank, OverlapAxis::Vertical, 0.05, 0.6);
/// assert_eq!(refused, Err(OverlapRefusal::Blank));
/// # Ok::<(), OverlapRefusal>(())
/// ```
pub fn find_strip_overlap(
    img_a: &RgbaImage,
    img_b: &RgbaImage,
    axis: OverlapAxis,
    min_ratio: f64,
    max_ratio: f64,
) -> Result<StripOverlap, OverlapRefusal> {
    let range = super::overlap_range((img_a, img_b), axis, (min_ratio, max_ratio));
    let (overlaps, cross) = range.ok_or(OverlapRefusal::TooSmall)?;
    let strips = planes::Strips::new((img_a, img_b), axis, *overlaps.end(), cross);
    let places: Vec<Measured> = search::best_places(&strips, &overlaps)
        .ok_or(OverlapRefusal::Blank)?
        .into_iter()
        .map(|place| strips.measure(place))
        .collect();
    decide(&places)
}

/// A place with its likeness over all lines at full size.
#[derive(Debug, Clone, Copy)]
struct Measured {
    place: Place,
    likeness: f64,
    /// Lines with print, and the rows that they form.
    printed: u32,
    rows: u32,
}

impl Measured {
    fn strength(&self) -> f64 {
        strength(self.printed, self.likeness)
    }

    /// Two parts cut from one picture are equal where they overlap. Then a longer overlap that is only alike is a repeated
    /// part of the page. Without an equal one, the strongest is the best.
    fn rank(&self) -> (bool, f64) {
        (1.0 - self.likeness < EQUAL, self.strength())
    }

    /// Whether the print is more than a rule or a single row.
    fn is_enough(&self) -> bool {
        let is_dense = f64::from(self.printed) >= DENSE * f64::from(self.place.overlap);
        self.rows >= 2 || is_dense && (self.printed > ONE_ROW || self.likeness >= CLOSE)
    }

    /// Whether there is reason to doubt `best`: as much print here, or print that is more alike.
    fn rivals(&self, best: &Self) -> bool {
        f64::from(self.printed) >= RIVAL_PRINT * f64::from(best.printed)
            || self.is_enough() && self.likeness >= best.likeness
    }

    fn is_apart(&self, other: &Self) -> bool {
        let lines = i64::from(self.place.overlap) - i64::from(other.place.overlap);
        lines.abs() > SAME_PLACE || (self.place.drift - other.place.drift).abs() > SAME_PLACE
    }
}

/// The place with the strongest proof, when it is a proof and no other place has one as good.
fn decide(places: &[Measured]) -> Result<StripOverlap, OverlapRefusal> {
    // Of the places next to each other only the one that fits best.
    let is_top = |place: &&Measured| {
        let mut near = places.iter().filter(|other| !other.is_apart(place));
        near.all(|other| other.likeness <= place.likeness)
    };
    let alike = || {
        places
            .iter()
            .filter(is_top)
            .filter(|place| place.likeness >= ALIKE)
    };
    let best = alike()
        .filter(|place| place.is_enough())
        .max_by(|a, b| a.rank().partial_cmp(&b.rank()).expect("no NaN"));
    let Some(best) = best else {
        // Stripes along the axis are alike everywhere.
        let has_stripes = alike().any(|place| place.printed == 0);
        return Err(if has_stripes {
            OverlapRefusal::Ambiguous
        } else {
            OverlapRefusal::NoOverlap
        });
    };
    let runner_up = places
        .iter()
        .filter(|other| other.is_apart(best))
        .filter(|other| other.rivals(best))
        .map(|other| other.likeness)
        .fold(0.0, f64::max);
    if 1.0 - best.likeness + EXACT > RIVAL * (1.0 - runner_up + EXACT) {
        return Err(OverlapRefusal::Ambiguous);
    }
    Ok(StripOverlap {
        overlap: best.place.overlap,
        drift: best.place.drift,
        likeness: best.likeness,
        printed: best.printed,
        runner_up,
    })
}
