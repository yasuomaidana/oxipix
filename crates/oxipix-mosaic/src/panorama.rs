//! Panorama stitching of overlapping frames: ORB keypoints propose a homography between each frame and the one
//! before it, block correlation refines and verifies it, and a feathered blend puts every warped frame on one
//! canvas.

mod blocks;
mod features;
mod homography;
mod register;
#[cfg(test)]
mod scenes;
#[cfg(test)]
mod tests;

use super::error::MosaicError;
use features::Frame;
use homography::{Mat3, apply, invert, multiply};
use image::{GrayImage, Luma, RgbaImage};
use oxipix_imgproc::warp::warp_perspective;
use register::{Refusal, register_all};

/// Part of a pixel by which a frame may stand out of the canvas.
const SLACK: f64 = 0.25;

/// Weight of a frame pixel: 1 from `blend` pixels inside its edges, falling to nearly 0 at the edge. It is rounded
/// up, so that no pixel of a large frame is left without weight.
fn edge_weights(w: u32, h: u32) -> GrayImage {
    let blend = (w.min(h) / 8).max(1);
    GrayImage::from_fn(w, h, |x, y| {
        let edge = (x + 1).min(w - x).min(y + 1).min(h - y).min(blend);
        Luma([(edge * 255).div_ceil(blend) as u8])
    })
}

/// Canvas holding every frame under the maps `to_first`: its top-left corner and size.
fn canvas(sizes: &[(u32, u32)], to_first: &[Mat3]) -> Result<(i64, i64, u32, u32), MosaicError> {
    let bad = || {
        MosaicError::RegistrationError("The frames do not form a plausible panorama".to_string())
    };
    let mut bounds = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for ((w, h), m) in sizes.iter().zip(to_first) {
        let (right, bottom) = (
            f64::from(w.saturating_sub(1)),
            f64::from(h.saturating_sub(1)),
        );
        for corner in [(0.0, 0.0), (right, 0.0), (right, bottom), (0.0, bottom)] {
            let (x, y) = apply(m, corner);
            if !(x.is_finite() && y.is_finite()) {
                return Err(bad());
            }
            bounds = (
                bounds.0.min(x),
                bounds.1.min(y),
                bounds.2.max(x),
                bounds.3.max(y),
            );
        }
    }
    // A frame that is a fraction of a pixel off must not add a row or column that is nearly empty.
    let (left, top) = ((bounds.0 + SLACK).floor(), (bounds.1 + SLACK).floor());
    let (w, h) = (
        (bounds.2 - SLACK).ceil() - left + 1.0,
        (bounds.3 - SLACK).ceil() - top + 1.0,
    );
    let frames: f64 = sizes
        .iter()
        .map(|(w, h)| f64::from(*w) * f64::from(*h))
        .sum();
    if w * h > 4.0 * frames {
        return Err(bad());
    }
    Ok((left as i64, top as i64, w as u32, h as u32))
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
        let inverse = invert(map)
            .ok_or_else(|| MosaicError::RegistrationError("A frame map is singular".to_string()))?;
        let m: [f32; 9] = inverse.map(|v| v as f32);
        let warped = warp_perspective(*frame, &m, (cw, ch));
        let weights = warp_perspective(&edge_weights(frame.width(), frame.height()), &m, (cw, ch));
        for (i, (px, wv)) in warped
            .as_raw()
            .as_chunks::<4>()
            .0
            .iter()
            .zip(weights.iter())
            .enumerate()
        {
            let w = f32::from(*wv) / 255.0;
            weight[i] += w;
            colour[i * 3..][..3]
                .iter_mut()
                .zip(px)
                .for_each(|(c, v)| *c += w * f32::from(*v));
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
/// proposal is moved to where small blocks of both frames correlate best, and is taken only when most blocks of the
/// shared part look alike. The warped frames are blended with weights that fall towards their edges (see
/// [`super::stitch_frames_feathered`] for pure translations). The first frame keeps its pixels and the others are
/// warped into its plane; uncovered canvas is white and the result is opaque. One frame is returned as it is.
///
/// It is meant for photos of flat things, pages of text included: frames should share a fifth of their height or
/// width, and may be turned against each other.
///
/// Fails when there are no frames, when two consecutive frames share too few features (they need texture and
/// at least 35 pixels on each side), when they fit together at more than one offset (rows that repeat), or when the
/// maps do not give a plausible canvas.
pub fn stitch_panorama(frames: &[&RgbaImage]) -> Result<RgbaImage, MosaicError> {
    let Some(first) = frames.first() else {
        return Err(MosaicError::InvalidDimensions {
            width: 0,
            height: 0,
            reason: "No frames provided for panorama stitching".to_string(),
        });
    };
    if frames.len() == 1 {
        return Ok((*first).clone());
    }
    let reduced: Vec<Frame> = frames.iter().map(|f| Frame::new(f)).collect();
    let to_first = register_all(&reduced).map_err(|(k, refusal)| {
        let reason = match refusal {
            Refusal::NoOverlap => "share too few features",
            Refusal::Ambiguous => "look the same at more than one offset",
        };
        MosaicError::RegistrationError(format!("Frames {k} and {} {reason}", k + 1))
    })?;
    let sizes: Vec<(u32, u32)> = frames.iter().map(|f| f.dimensions()).collect();
    let (left, top, cw, ch) = canvas(&sizes, &to_first)?;
    let shift = [1.0, 0.0, -left as f64, 0.0, 1.0, -top as f64, 0.0, 0.0, 1.0];
    let to_canvas: Vec<Mat3> = to_first.iter().map(|m| multiply(&shift, m)).collect();
    blend(frames, &to_canvas, (cw, ch))
}
