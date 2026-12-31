//! Panorama stitching of overlapping frames: ORB keypoints propose a homography between each frame and the one
//! before it, block correlation refines it, a survey of the shared part verifies it, and a feathered blend puts
//! every warped frame on one canvas.

mod blocks;
mod blotches;
mod features;
mod homography;
mod register;
#[cfg(test)]
pub(crate) mod scenes;
mod survey;
#[cfg(test)]
mod tests;

use super::error::MosaicError;
use crate::registration::OverlapRefusal;
use features::Frame;
use homography::{Mat3, apply, corners, folds, invert, multiply};
use image::{GrayImage, Luma, RgbaImage};
use oxipix_imgproc::warp::remap;
use register::register_all;
use thiserror::Error;

/// Why [`try_stitch_panorama`] made no picture.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum PanoramaError {
    /// Two consecutive frames were not joined.
    #[error("Frames {first} and {}: {refusal}", first + 1)]
    Refused {
        /// Index of the earlier one of the two frames, from 0.
        first: usize,
        /// Why they were not joined.
        refusal: OverlapRefusal,
    },
    /// There are no frames, or their maps give no plausible canvas.
    #[error(transparent)]
    Mosaic(#[from] MosaicError),
}

impl From<PanoramaError> for MosaicError {
    /// The error of [`stitch_panorama`].
    fn from(error: PanoramaError) -> Self {
        let (first, reason) = match error {
            PanoramaError::Mosaic(error) => return error,
            PanoramaError::Refused {
                first,
                refusal: OverlapRefusal::Ambiguous,
            } => (first, "look the same at more than one offset"),
            PanoramaError::Refused { first, .. } => (first, "share too few features"),
        };
        Self::RegistrationError(format!("Frames {first} and {} {reason}", first + 1))
    }
}

/// How far from the middle of its outermost pixels a frame still covers a canvas pixel. A little over half a pixel,
/// so that rounding does not decide about a pixel that is covered by half.
const EDGE: f64 = 0.5 + 1e-6;
/// Canvas rows blended at a time, which bounds the memory for the positions read.
const BAND: u32 = 64;

/// Weight of a frame pixel: 1 from `blend` pixels inside its edges, falling to nearly 0 at the edge. It is rounded
/// up, so that no pixel of a large frame is left without weight.
fn edge_weights(w: u32, h: u32) -> GrayImage {
    let blend = (w.min(h) / 8).max(1);
    GrayImage::from_fn(w, h, |x, y| {
        let edge = (x + 1).min(w - x).min(y + 1).min(h - y).min(blend);
        Luma([(edge * 255).div_ceil(blend) as u8])
    })
}

/// The left, top, right and bottom of a frame of size `(w, h)` under `map`.
fn bounds(map: &Mat3, size: (u32, u32)) -> [f64; 4] {
    let corners = corners(size).map(|c| apply(map, c));
    let (x, y) = (corners.map(|c| c.0), corners.map(|c| c.1));
    let least = |v: [f64; 4]| v.into_iter().fold(f64::MAX, f64::min);
    let most = |v: [f64; 4]| v.into_iter().fold(f64::MIN, f64::max);
    [least(x), least(y), most(x), most(y)]
}

/// Canvas holding every frame under the maps `to_first`: its top-left corner and size.
fn canvas(sizes: &[(u32, u32)], to_first: &[Mat3]) -> Result<(i64, i64, u32, u32), MosaicError> {
    let all = sizes.iter().zip(to_first).map(|(size, m)| bounds(m, *size));
    let [left, top, right, bottom] = all
        .reduce(|a, b| {
            [
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]
        })
        .unwrap_or_default()
        // A frame that is a fraction of a pixel off must not add a row or column that it does not fill.
        .map(f64::round);
    let (w, h) = (right - left + 1.0, bottom - top + 1.0);
    let frames: f64 = sizes
        .iter()
        .map(|(w, h)| f64::from(*w) * f64::from(*h))
        .sum();
    let whole = sizes.iter().zip(to_first).all(|(size, m)| !folds(m, *size));
    // The comparison is false also for an area that is not a number.
    let plausible = whole && w * h <= 4.0 * frames;
    if !plausible {
        return Err(MosaicError::RegistrationError(
            "The frames do not form a plausible panorama".to_string(),
        ));
    }
    Ok((left as i64, top as i64, w as u32, h as u32))
}

/// Where each canvas pixel of the rectangle at `(left, top)` reads a frame of size `(w, h)`. A pixel that the edge
/// of the frame covers reads its outermost pixels, however little the map is off; the others read nothing.
fn positions(
    to_frame: &Mat3,
    (w, h): (u32, u32),
    (left, top): (u32, u32),
    (across, down): (u32, u32),
) -> Vec<(f32, f32)> {
    let (right, bottom) = (f64::from(w) - 1.0, f64::from(h) - 1.0);
    let covered = |v: f64, last: f64| (-EDGE..=last + EDGE).contains(&v);
    (top..top + down)
        .flat_map(|y| (left..left + across).map(move |x| (f64::from(x), f64::from(y))))
        .map(|canvas| {
            let (x, y) = apply(to_frame, canvas);
            if covered(x, right) && covered(y, bottom) {
                (x.clamp(0.0, right) as f32, y.clamp(0.0, bottom) as f32)
            } else {
                (-1.0, -1.0)
            }
        })
        .collect()
}

/// Adds every frame warped onto the canvas to running sums and normalises. Uncovered pixels are white.
fn blend(
    frames: &[&RgbaImage],
    to_canvas: &[Mat3],
    (cw, ch): (u32, u32),
) -> Result<RgbaImage, MosaicError> {
    let pixels = cw as usize * ch as usize;
    let (mut colour, mut weight) = (vec![0f32; pixels * 3], vec![0f32; pixels]);
    for (frame, map) in frames.iter().zip(to_canvas) {
        let to_frame = invert(map)
            .ok_or_else(|| MosaicError::RegistrationError("A frame map is singular".to_string()))?;
        let size = frame.dimensions();
        let weights = edge_weights(size.0, size.1);
        // The canvas pixels that the frame can reach.
        let [left, top, right, bottom] = bounds(map, size);
        let clip = |v: f64, side: u32| v.clamp(0.0, f64::from(side)) as u32;
        let (left, right) = (clip(left - 1.0, cw), clip(right + 2.0, cw));
        let (top, bottom) = (clip(top - 1.0, ch), clip(bottom + 2.0, ch));
        for y in (top..bottom).step_by(BAND as usize) {
            let part = (right - left, BAND.min(bottom - y));
            let read = positions(&to_frame, size, (left, y), part);
            let warped = remap(*frame, &read, part);
            let warped_weights = remap(&weights, &read, part);
            for (x, y_in, wv) in warped_weights.enumerate_pixels() {
                let i = (y + y_in) as usize * cw as usize + (left + x) as usize;
                let w = f32::from(wv.0[0]) / 255.0;
                weight[i] += w;
                colour[i * 3..][..3]
                    .iter_mut()
                    .zip(warped.get_pixel(x, y_in).0)
                    .for_each(|(c, v)| *c += w * f32::from(v));
            }
        }
    }
    let mut out = vec![255u8; pixels * 4];
    for ((px, c), w) in out
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(colour.as_chunks::<3>().0)
        .zip(&weight)
    {
        if *w > 0.0 {
            px[..3]
                .iter_mut()
                .zip(c)
                .for_each(|(o, v)| *o = (v / w + 0.5) as u8);
        }
    }
    Ok(RgbaImage::from_raw(cw, ch, out).expect("four bytes per canvas pixel"))
}

/// Stitches overlapping frames, given in order with each overlapping the one before, into one picture.
///
/// ORB keypoints matched between consecutive frames propose homographies from each frame to the previous one. A
/// proposal is moved to where small blocks of both frames correlate best. It is taken only when a comparison in small
/// squares finds the frames alike all over the part that they would share: print that only one of them shows there,
/// or that differs over more than a few squares, is a reason to refuse. Frames of less than 7.7 megapixels are
/// compared as they are and larger ones reduced, but to no less than 3 megapixels. The warped frames are blended with
/// weights that fall towards their edges (see [`super::stitch_frames_feathered`] for pure translations). The first
/// frame keeps its pixels and the others are warped into its plane; every pixel that a frame covers appears,
/// uncovered canvas is white and the result is opaque. One frame is returned as it is.
///
/// It is meant for photos of flat things, pages of text included, which may be turned against each other. **Let
/// neighbours share at least a quarter of their height or width.** Below a fifth many pairs are refused, and so are
/// very noisy photos, and photos of which one has glare, a finger or a fold where the other shows print. Noise may
/// differ from place to place: photos that are partly overexposed, whitened like a scan or shrunk by a messenger
/// register from about 2 megapixels on. Noise that neighbouring pixels share is easily taken for faint print: photos
/// with strong noise that JPEG has compressed much are often refused, and so are photos of poor light that the phone
/// has smoothed, most of all below 7.7 megapixels. Screenshots that share a fixed header are refused, because it is
/// in both at another place.
///
/// # What it cannot tell
///
/// When the last rows of one photo and the first rows of the next one are printed exactly alike, prices included, and
/// nothing else is in sight there, the pictures are the same as those of a true overlap: photos that do not overlap
/// are then stitched, and the repeated rows appear once. Runs of up to about three rows of a page 35 rows high are
/// too short to be accepted. An overlap of a quarter or more avoids this unless a whole quarter of a photo is bought
/// again.
///
/// A small difference in what is otherwise alike can go unnoticed. **A single changed digit is often missed when a
/// whole page is in the photo, whatever the size of the photo, so two documents that differ in one digit can be
/// joined.** Now and then a whole changed amount is missed too, more often the smaller it is printed, and so is print
/// that hardly stands out from the noise. The more pixels a character has after the reduction above, the likelier it
/// is seen. When the print is faded and the photo is noisy, only the dark print is compared: two receipts of one shop
/// with the same header can then be joined although all goods differ. A panorama is no proof that all print in the
/// shared part is equal; compare the number and the total of an invoice yourself.
///
/// # Errors
///
/// Fails when there are no frames, when two consecutive frames do not agree anywhere on a large enough part (they
/// need texture and at least 35 pixels on each side), when they fit together at more than one offset (rows that
/// repeat), or when the maps do not give a plausible canvas. [`try_stitch_panorama`] tells these apart.
pub fn stitch_panorama(frames: &[&RgbaImage]) -> Result<RgbaImage, MosaicError> {
    try_stitch_panorama(frames).map_err(MosaicError::from)
}

/// [`stitch_panorama`] with an error that names the two frames that were not joined and the reason.
///
/// # Errors
///
/// [`PanoramaError::Refused`] with [`OverlapRefusal::NoOverlap`] or [`OverlapRefusal::Ambiguous`] when two consecutive
/// frames do not belong together for sure, and [`PanoramaError::Mosaic`] for everything else.
pub fn try_stitch_panorama(frames: &[&RgbaImage]) -> Result<RgbaImage, PanoramaError> {
    let Some(first) = frames.first() else {
        return Err(MosaicError::InvalidDimensions {
            width: 0,
            height: 0,
            reason: "No frames provided for panorama stitching".to_string(),
        }
        .into());
    };
    if frames.len() == 1 {
        return Ok((*first).clone());
    }
    let reduced: Vec<Frame> = frames.iter().map(|f| Frame::new(f)).collect();
    let to_first = register_all(&reduced)
        .map_err(|(first, refusal)| PanoramaError::Refused { first, refusal })?;
    drop(reduced); // the blend needs the memory of these copies
    let sizes: Vec<(u32, u32)> = frames.iter().map(|f| f.dimensions()).collect();
    let (left, top, cw, ch) = canvas(&sizes, &to_first)?;
    let shift = [1.0, 0.0, -left as f64, 0.0, 1.0, -top as f64, 0.0, 0.0, 1.0];
    let to_canvas: Vec<Mat3> = to_first.iter().map(|m| multiply(&shift, m)).collect();
    Ok(blend(frames, &to_canvas, (cw, ch))?)
}
