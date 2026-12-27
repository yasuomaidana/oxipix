//! Image stitching and multi-frame feathered composition.

mod fade;
mod pair;

use super::error::MosaicError;
use super::registration::OverlapAxis;
use image::{Rgba, RgbaImage};
use oxipix_core::rows::for_each_band;

/// Merges two vertically overlapping document image sections into a unified canvas.
pub fn stitch_pair_vertical(
    top: &RgbaImage,
    bottom: &RgbaImage,
    overlap_height: u32,
) -> Result<RgbaImage, MosaicError> {
    stitch_pair(top, bottom, overlap_height, OverlapAxis::Vertical)
}

/// Merges two horizontally overlapping document image sections into a unified canvas.
pub fn stitch_pair_horizontal(
    left: &RgbaImage,
    right: &RgbaImage,
    overlap_width: u32,
) -> Result<RgbaImage, MosaicError> {
    stitch_pair(left, right, overlap_width, OverlapAxis::Horizontal)
}

/// Rejects empty inputs; the message names the stitching direction.
fn check_dimensions(
    first: &RgbaImage,
    second: &RgbaImage,
    axis: OverlapAxis,
) -> Result<(), MosaicError> {
    let (w, h) = first.dimensions();
    let any_empty = [first, second]
        .iter()
        .any(|i| i.width() == 0 || i.height() == 0);
    if !any_empty {
        return Ok(());
    }
    let name = match axis {
        OverlapAxis::Vertical => "vertical",
        OverlapAxis::Horizontal => "horizontal",
    };
    Err(MosaicError::InvalidDimensions {
        width: w,
        height: h,
        reason: format!("Dimensions must be non-zero for {name} stitching"),
    })
}

/// Where two sections sit on the shared canvas.
struct PairLayout {
    axis: OverlapAxis,
    /// Overlap clamped to both sections' extents along the axis.
    overlap: u32,
    /// Position along the axis where the second section starts.
    seam_start: u32,
    width: u32,
    height: u32,
}

impl PairLayout {
    fn new(first: &RgbaImage, second: &RgbaImage, overlap: u32, axis: OverlapAxis) -> Self {
        let (w1, h1) = first.dimensions();
        let (w2, h2) = second.dimensions();
        // Along the axis the extents add up minus the overlap; across it the larger one wins.
        let (extent1, extent2, across) = match axis {
            OverlapAxis::Vertical => (h1, h2, w1.max(w2)),
            OverlapAxis::Horizontal => (w1, w2, h1.max(h2)),
        };
        let overlap = overlap.min(extent1).min(extent2);
        let along = extent1 + extent2 - overlap;
        let (width, height) = match axis {
            OverlapAxis::Vertical => (across, along),
            OverlapAxis::Horizontal => (along, across),
        };
        Self {
            axis,
            overlap,
            seam_start: extent1 - overlap,
            width,
            height,
        }
    }

    /// Canvas position of the second section's pixel `(x, y)` and its depth into the overlap.
    fn place(&self, x: u32, y: u32) -> (u32, u32, u32) {
        match self.axis {
            OverlapAxis::Vertical => (x, self.seam_start + y, y),
            OverlapAxis::Horizontal => (self.seam_start + x, y, x),
        }
    }
}

/// Cross-fades `second` over `first` along `axis`; the overlap is clamped to both extents.
fn stitch_pair(
    first: &RgbaImage,
    second: &RgbaImage,
    overlap: u32,
    axis: OverlapAxis,
) -> Result<RgbaImage, MosaicError> {
    check_dimensions(first, second, axis)?;
    let layout = PairLayout::new(first, second, overlap, axis);
    let size = (layout.width, layout.height);
    if axis == OverlapAxis::Vertical {
        return Ok(pair::stitch_down(first, second, layout.overlap, size));
    }

    let mut canvas = RgbaImage::from_pixel(layout.width, layout.height, Rgba([255, 255, 255, 255]));
    image::imageops::replace(&mut canvas, first, 0, 0);

    for (x, y, pixel) in second.enumerate_pixels() {
        let (canvas_x, canvas_y, depth) = layout.place(x, y);
        let out = if depth < layout.overlap {
            let alpha = depth as f32 / layout.overlap as f32;
            feather(canvas.get_pixel(canvas_x, canvas_y), pixel, alpha)
        } else {
            *pixel
        };
        canvas.put_pixel(canvas_x, canvas_y, out);
    }

    Ok(canvas)
}

/// Linear blend of the colour channels; the result is opaque.
fn feather(below: &Rgba<u8>, above: &Rgba<u8>, alpha: f32) -> Rgba<u8> {
    let mix = |c: usize| ((1.0 - alpha) * f32::from(below[c]) + alpha * f32::from(above[c])) as u8;
    Rgba([mix(0), mix(1), mix(2), 255])
}

/// Largest canvas `stitch_frames_feathered` will allocate, in pixels.
const MAX_CANVAS_PIXELS: u64 = 1 << 29;

/// A frame placed on the canvas: its pixels, size, canvas column of its first column and per-column weights.
struct Placed<'a> {
    raw: &'a [u8],
    width: usize,
    height: usize,
    /// Canvas column of the frame's first column and the frame's first row in canvas rows.
    origin: (usize, i64),
    /// Distance in pixels from each column to the nearer vertical edge (at least 1).
    edge: Vec<u32>,
}

/// Top-left corner and size of the canvas that holds every non-empty frame, checked against overflow.
fn canvas_bounds(frames: &[(&RgbaImage, i64, i64)]) -> Result<(i64, i64, u32, u32), MosaicError> {
    let overflow = || MosaicError::StitchError("Frame offsets overflow the canvas".to_string());
    let mut bounds: Option<(i64, i64, i64, i64)> = None;
    for (img, ox, oy) in frames
        .iter()
        .filter(|(i, _, _)| i.width() > 0 && i.height() > 0)
    {
        let right = ox
            .checked_add(i64::from(img.width()))
            .ok_or_else(overflow)?;
        let bottom = oy
            .checked_add(i64::from(img.height()))
            .ok_or_else(overflow)?;
        bounds = Some(bounds.map_or((*ox, *oy, right, bottom), |(l, t, r, b)| {
            (l.min(*ox), t.min(*oy), r.max(right), b.max(bottom))
        }));
    }
    let (left, top, right, bottom) = bounds.ok_or(MosaicError::InvalidDimensions {
        width: 0,
        height: 0,
        reason: "Every frame is empty".to_string(),
    })?;
    let (w, h) = (right.checked_sub(left), bottom.checked_sub(top));
    let too_big = || MosaicError::StitchError("The stitched canvas is too large".to_string());
    let (w, h) = (w.ok_or_else(too_big)?, h.ok_or_else(too_big)?);
    if w.checked_mul(h)
        .is_none_or(|px| px as u64 > MAX_CANVAS_PIXELS)
    {
        return Err(too_big());
    }
    Ok((left, top, w as u32, h as u32))
}

/// Adds the pixels of `frame` that lie on canvas row `y` to the running sums, weighted by how far each pixel is
/// from its frame's edges (full weight at `blend` pixels or more; with `blend` of 0 the frame overwrites).
fn accumulate_row(frame: &Placed, y: i64, blend: u32, sums: (&mut [f32], &mut [f32])) {
    let fy = y - frame.origin.1;
    if fy < 0 || fy >= frame.height as i64 {
        return;
    }
    let fy = fy as usize;
    let row_edge = (fy + 1).min(frame.height - fy) as u32;
    let line = &frame.raw[fy * frame.width * 4..][..frame.width * 4];
    let (colour, weight) = sums;
    let start = frame.origin.0;
    for (fx, pixel) in line.as_chunks::<4>().0.iter().enumerate() {
        let cx = start + fx;
        let w = if blend == 0 {
            colour[cx * 3..][..3].fill(0.0);
            weight[cx] = 0.0;
            1.0
        } else {
            frame.edge[fx].min(row_edge).min(blend) as f32 / blend as f32
        };
        weight[cx] += w;
        for (sum, c) in colour[cx * 3..][..3].iter_mut().zip(pixel) {
            *sum += w * f32::from(*c);
        }
    }
}

/// Stitches multiple RGBA frames with pixel offsets and linear alpha feathering.
///
/// Each frame's top-left corner goes to its `(x, y)` offset (negative offsets are fine; the canvas grows to
/// hold everything). Where frames overlap, each pixel is weighted by its distance to the edge of its own frame,
/// reaching full weight `blend_width_px` pixels in; with a blend width of 0 later frames overwrite earlier ones.
/// The result is opaque, white where no frame reaches.
pub fn stitch_frames_feathered(
    frames: &[(&RgbaImage, i64, i64)],
    blend_width_px: u32,
) -> Result<RgbaImage, MosaicError> {
    if frames.is_empty() {
        return Err(MosaicError::InvalidDimensions {
            width: 0,
            height: 0,
            reason: "No frames provided for feathered stitching".to_string(),
        });
    }
    let (left, top, width, height) = canvas_bounds(frames)?;
    let placed: Vec<Placed> = frames
        .iter()
        .filter(|(img, _, _)| img.width() > 0 && img.height() > 0)
        .map(|(img, ox, oy)| {
            let w = img.width() as usize;
            Placed {
                raw: img.as_raw(),
                width: w,
                height: img.height() as usize,
                origin: ((ox - left) as usize, *oy),
                edge: (0..w).map(|x| (x + 1).min(w - x) as u32).collect(),
            }
        })
        .collect();

    let canvas_w = width as usize;
    let mut out = vec![0u8; canvas_w * height as usize * 4];
    for_each_band(&mut out, canvas_w * 4, |first, band| {
        let mut colour = vec![0f32; canvas_w * 3];
        let mut weight = vec![0f32; canvas_w];
        for (k, row) in band.chunks_exact_mut(canvas_w * 4).enumerate() {
            colour.fill(0.0);
            weight.fill(0.0);
            let y = top + (first + k) as i64;
            for frame in &placed {
                accumulate_row(frame, y, blend_width_px, (&mut colour, &mut weight));
            }
            let covered = row
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(colour.as_chunks::<3>().0)
                .zip(&weight);
            for ((px, c), w) in covered {
                if *w > 0.0 {
                    let scale = 1.0 / w;
                    px[..3]
                        .iter_mut()
                        .zip(c)
                        .for_each(|(o, v)| *o = (v * scale + 0.5) as u8);
                    px[3] = 255;
                } else {
                    px.fill(255);
                }
            }
        }
    });
    Ok(RgbaImage::from_raw(width, height, out).expect("four bytes per canvas pixel"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid(w: u32, h: u32, v: u8) -> RgbaImage {
        RgbaImage::from_pixel(w, h, Rgba([v, v, v, 255]))
    }

    #[test]
    fn frames_keep_their_pixels_outside_the_overlap_and_blend_inside_it() {
        let (a, b) = (solid(10, 4, 0), solid(10, 4, 200));
        let out = stitch_frames_feathered(&[(&a, 0, 0), (&b, 6, 0)], 4).unwrap();
        assert_eq!(out.dimensions(), (16, 4));
        assert_eq!(out.get_pixel(2, 1)[0], 0);
        assert_eq!(out.get_pixel(14, 1)[0], 200);
        let seam: Vec<u8> = (6..10).map(|x| out.get_pixel(x, 1)[0]).collect();
        assert!(
            seam.windows(2).all(|p| p[0] <= p[1]) && seam[0] < seam[3],
            "{seam:?}"
        );
        assert!(out.pixels().all(|p| p[3] == 255));
    }

    #[test]
    fn negative_offsets_grow_the_canvas_and_gaps_are_white() {
        let (a, b) = (solid(4, 4, 10), solid(4, 4, 20));
        let out = stitch_frames_feathered(&[(&a, 0, 0), (&b, -6, 5)], 2).unwrap();
        assert_eq!(out.dimensions(), (10, 9));
        assert_eq!(out.get_pixel(6, 0), &Rgba([10, 10, 10, 255]));
        assert_eq!(out.get_pixel(0, 5), &Rgba([20, 20, 20, 255]));
        assert_eq!(out.get_pixel(0, 0), &Rgba([255, 255, 255, 255]));
    }

    #[test]
    fn a_blend_width_of_zero_lets_later_frames_overwrite() {
        let (a, b) = (solid(6, 3, 5), solid(6, 3, 90));
        let out = stitch_frames_feathered(&[(&a, 0, 0), (&b, 3, 0)], 0).unwrap();
        assert_eq!(out.get_pixel(1, 1)[0], 5);
        assert_eq!(out.get_pixel(4, 1)[0], 90);
    }

    #[test]
    fn empty_oversized_and_overflowing_requests_are_errors() {
        let a = solid(4, 4, 1);
        let empty = RgbaImage::new(0, 3);
        assert!(matches!(
            stitch_frames_feathered(&[], 3),
            Err(MosaicError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            stitch_frames_feathered(&[(&empty, 0, 0)], 3),
            Err(MosaicError::InvalidDimensions { .. })
        ));
        for frames in [[(&a, i64::MAX, 0)], [(&a, 0, i64::MAX)]] {
            let err = stitch_frames_feathered(&frames, 3).unwrap_err();
            assert_eq!(
                err.to_string(),
                "Stitching failure: Frame offsets overflow the canvas"
            );
        }
        for far in [
            [(&a, 0, 0), (&a, i64::MAX - 8, 0)],
            [(&a, 0, 0), (&a, 1 << 40, 0)],
        ] {
            assert_eq!(
                stitch_frames_feathered(&far, 3).unwrap_err().to_string(),
                "Stitching failure: The stitched canvas is too large"
            );
        }
        assert_eq!(
            stitch_frames_feathered(&[(&empty, 0, 0), (&a, 0, 0)], 1)
                .unwrap()
                .dimensions(),
            (4, 4)
        );
    }
}
