//! Image stitching and multi-frame feathered composition.

mod blend;
mod frames;
mod pair;

use super::error::MosaicError;
use super::registration::OverlapAxis;
use image::RgbaImage;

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

/// Cross-fades `second` over `first` along `axis`; the overlap is clamped to both extents.
fn stitch_pair(
    first: &RgbaImage,
    second: &RgbaImage,
    overlap: u32,
    axis: OverlapAxis,
) -> Result<RgbaImage, MosaicError> {
    check_dimensions(first, second, axis)?;
    let (w1, h1) = first.dimensions();
    let (w2, h2) = second.dimensions();
    // Along the axis the extents add up minus the overlap; across it the larger one wins.
    Ok(match axis {
        OverlapAxis::Vertical => {
            let overlap = overlap.min(h1).min(h2);
            pair::stitch_down(first, second, overlap, (w1.max(w2), h1 + h2 - overlap))
        }
        OverlapAxis::Horizontal => {
            let overlap = overlap.min(w1).min(w2);
            pair::stitch_across(first, second, overlap, (w1 + w2 - overlap, h1.max(h2)))
        }
    })
}

/// Largest canvas `stitch_frames_feathered` will allocate, in pixels.
const MAX_CANVAS_PIXELS: u64 = 1 << 29;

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
    let placed: Vec<(&RgbaImage, usize, usize)> = frames
        .iter()
        .filter(|(img, _, _)| img.width() > 0 && img.height() > 0)
        .map(|(img, ox, oy)| (*img, (ox - left) as usize, (oy - top) as usize))
        .collect();
    Ok(frames::stitch(&placed, (width, height), blend_width_px))
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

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
    fn the_middle_of_a_shared_part_is_the_mean() {
        let (a, b) = (solid(40, 30, 10), solid(40, 30, 21));
        let out = stitch_frames_feathered(&[(&a, 0, 0), (&b, 0, 10)], 4).unwrap();
        // Rows 13 to 26 are at least 4 pixels inside both frames.
        assert_eq!(out.get_pixel(20, 13), &Rgba([16, 16, 16, 255]));
        assert_eq!(out.get_pixel(0, 26), &Rgba([16, 16, 16, 255]));
        assert_eq!(out.get_pixel(20, 10)[0], 12);
        assert_eq!(out.get_pixel(20, 29)[0], 19);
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
