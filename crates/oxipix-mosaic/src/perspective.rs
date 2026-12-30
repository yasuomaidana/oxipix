//! Perspective homography quadrilateral unwarping and document dewarping.

use super::error::MosaicError;
use super::simd::canvas::paint;
use image::{GrayImage, RgbaImage};
use oxipix_core::luma::rgba_to_luma_vec;
use oxipix_imgproc::contours::{Retrieval, bounding_rect, contour_area, find_contours};
use oxipix_imgproc::threshold::{otsu_level, threshold_binary};
use oxipix_imgproc::warp::homography;

/// Unwarps a quadrilateral region from an RGBA image into an axis-aligned rectangular destination image.
///
/// The corners go clockwise from the top-left. With the `gpu` feature the warp runs as a single RGBA pass
/// through `oxipix_gpu`; otherwise it is one bilinear pass of [`oxipix_imgproc::warp::warp_perspective`].
/// Destination pixels that fall outside the source are transparent black on the CPU and white on the GPU.
pub fn unwarp_quad_rgba(
    parent: &RgbaImage,
    quad: &[(f64, f64); 4],
    dst_w: u32,
    dst_h: u32,
) -> Result<RgbaImage, MosaicError> {
    let (src_w, src_h) = parent.dimensions();
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(MosaicError::InvalidDimensions {
            width: dst_w,
            height: dst_h,
            reason: "Dimensions must be non-zero for unwarping".to_string(),
        });
    }

    if is_axis_aligned(quad) {
        return Ok(crop_axis_aligned(parent, quad, dst_w, dst_h));
    }

    let map = destination_to_source(quad, dst_w, dst_h)?;
    Ok(warp(parent, &map, dst_w, dst_h))
}

/// The row-major 3x3 matrix taking a destination pixel to its position in the source quadrilateral.
fn destination_to_source(
    quad: &[(f64, f64); 4],
    dst_w: u32,
    dst_h: u32,
) -> Result<[f32; 9], MosaicError> {
    let (right, bottom) = (
        dst_w.saturating_sub(1).max(1) as f32,
        dst_h.saturating_sub(1).max(1) as f32,
    );
    let rect = [(0.0, 0.0), (right, 0.0), (right, bottom), (0.0, bottom)];
    let corners = quad.map(|(x, y)| (x as f32, y as f32));
    homography(&rect, &corners).ok_or_else(|| {
        MosaicError::PerspectiveError(
            "Homography failed: the quadrilateral is degenerate".to_string(),
        )
    })
}

/// Warps on the GPU when the `gpu` feature is on.
#[cfg(feature = "gpu")]
fn warp(parent: &RgbaImage, map: &[f32; 9], dst_w: u32, dst_h: u32) -> RgbaImage {
    use oxipix_gpu::GpuImageExt;
    parent.gpu_warp_perspective(map, dst_w, dst_h)
}

/// Warps on the CPU.
#[cfg(not(feature = "gpu"))]
fn warp(parent: &RgbaImage, map: &[f32; 9], dst_w: u32, dst_h: u32) -> RgbaImage {
    warp_cpu(parent, map, dst_w, dst_h)
}

/// One bilinear pass over all four channels.
#[cfg(any(test, not(feature = "gpu")))]
fn warp_cpu(parent: &RgbaImage, map: &[f32; 9], dst_w: u32, dst_h: u32) -> RgbaImage {
    oxipix_imgproc::warp::warp_perspective(parent, map, (dst_w, dst_h))
}

/// True when the quad's edges are within a pixel of horizontal and vertical.
fn is_axis_aligned(quad: &[(f64, f64); 4]) -> bool {
    (quad[0].1 - quad[1].1).abs() < 1.0
        && (quad[3].1 - quad[2].1).abs() < 1.0
        && (quad[0].0 - quad[3].0).abs() < 1.0
        && (quad[1].0 - quad[2].0).abs() < 1.0
}

/// Copies the `dst_w` x `dst_h` window whose top-left corner is the quad's first vertex,
/// clipped to the source.
fn crop_axis_aligned(
    parent: &RgbaImage,
    quad: &[(f64, f64); 4],
    dst_w: u32,
    dst_h: u32,
) -> RgbaImage {
    let (src_w, src_h) = parent.dimensions();
    let x0 = (quad[0].0.max(0.0) as u32).min(src_w.saturating_sub(1));
    let y0 = (quad[0].1.max(0.0) as u32).min(src_h.saturating_sub(1));
    let w = dst_w.min(src_w.saturating_sub(x0));
    let h = dst_h.min(src_h.saturating_sub(y0));
    let (left, top) = (x0 as usize, y0 as usize);
    paint((w, h), |rows, strip| {
        let columns = left..left + w as usize;
        strip.copy_rows(parent, top + rows.start..top + rows.end, columns);
    })
}

/// Black and white picture of the page: the pixels on the minority side of Otsu's level are white, so a bright
/// page on a dark desk and a dark box on white paper both come out as one white shape.
fn page_mask(gray: &GrayImage) -> GrayImage {
    let mut mask = threshold_binary(gray, otsu_level(gray));
    let white = mask.iter().filter(|v| **v != 0).count();
    if white * 2 > mask.len() {
        mask.iter_mut().for_each(|v| *v = 255 - *v);
    }
    mask
}

/// Automatically detects dominant document boundary quad and dewarps tilted page if found.
///
/// The page is the outer contour with the largest area that is at least `min_area_fraction` of the picture
/// (limited to 5%..95%), found with [`find_contours`] on an Otsu mask. A page that fills the frame (96% in both
/// directions) is left alone.
pub fn auto_dewarp_dominant_quad(
    img: &mut RgbaImage,
    min_area_fraction: f32,
) -> Result<(), MosaicError> {
    let (width, height) = img.dimensions();
    if width < 10 || height < 10 {
        return Ok(());
    }

    let total_area = f64::from(width) * f64::from(height);
    let min_area = total_area * f64::from(min_area_fraction.clamp(0.05, 0.95));

    let gray = GrayImage::from_raw(width, height, rgba_to_luma_vec(img))
        .expect("one luma value per pixel");
    let contours = find_contours(&page_mask(&gray), Retrieval::External);

    // The page is the largest loop that has at least four points.
    let page = contours
        .iter()
        .filter(|contour| contour.points.len() >= 4)
        .map(|contour| (contour_area(&contour.points), &contour.points))
        .filter(|(area, _)| *area >= min_area)
        .max_by(|a, b| a.0.total_cmp(&b.0));
    let Some((min_x, min_y, max_x, max_y)) = page.and_then(|(_, points)| bounding_rect(points))
    else {
        return Ok(());
    };

    // The bounding box includes its last row and column.
    let (page_w, page_h) = ((max_x - min_x + 1) as u32, (max_y - min_y + 1) as u32);
    if f64::from(page_w) >= f64::from(width) * 0.96 && f64::from(page_h) >= f64::from(height) * 0.96
    {
        return Ok(());
    }

    let quad = [
        (f64::from(min_x), f64::from(min_y)),
        (f64::from(max_x), f64::from(min_y)),
        (f64::from(max_x), f64::from(max_y)),
        (f64::from(min_x), f64::from(max_y)),
    ];
    // The quad is the bounding box, so it is axis-aligned and unwarping is a plain crop of the page.
    *img = crop_axis_aligned(img, &quad, page_w, page_h);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn axis_aligned_quad_is_a_crop() {
        let img = RgbaImage::from_fn(20, 20, |x, y| Rgba([x as u8, y as u8, 0, 255]));
        let quad = [(5.0, 5.0), (15.0, 5.0), (15.0, 15.0), (5.0, 15.0)];
        let out = unwarp_quad_rgba(&img, &quad, 10, 10).unwrap();
        assert_eq!(out.dimensions(), (10, 10));
        assert_eq!(out.get_pixel(0, 0), &Rgba([5, 5, 0, 255]));
    }

    #[cfg(feature = "gpu")]
    #[test]
    fn gpu_and_cpu_warps_agree_in_the_interior() {
        let img = RgbaImage::from_fn(120, 90, |x, y| {
            Rgba([(x * 2) as u8, (y * 2) as u8, 100, 255])
        });
        let quad = [(10.0, 8.0), (110.0, 14.0), (104.0, 80.0), (6.0, 72.0)];
        let map = destination_to_source(&quad, 80, 60).unwrap();
        let gpu = warp(&img, &map, 80, 60);
        let cpu = warp_cpu(&img, &map, 80, 60);
        let mut worst = 0i16;
        for y in 2..58 {
            for x in 2..78 {
                for c in 0..4 {
                    let d = (i16::from(gpu.get_pixel(x, y)[c]) - i16::from(cpu.get_pixel(x, y)[c]))
                        .abs();
                    worst = worst.max(d);
                }
            }
        }
        assert!(worst <= 2, "worst interior channel difference {worst}");
    }

    #[test]
    fn a_zero_target_maps_like_a_one_pixel_target() {
        let quad = [(10.0, 8.0), (110.0, 14.0), (104.0, 80.0), (6.0, 72.0)];
        assert_eq!(
            destination_to_source(&quad, 0, 0).unwrap(),
            destination_to_source(&quad, 1, 2).unwrap()
        );
    }

    #[test]
    fn a_skewed_quad_is_rectified_to_the_requested_size() {
        let img = RgbaImage::from_pixel(120, 90, Rgba([40, 80, 120, 255]));
        let quad = [(10.0, 8.0), (110.0, 14.0), (104.0, 80.0), (6.0, 72.0)];
        let out = unwarp_quad_rgba(&img, &quad, 80, 60).unwrap();
        assert_eq!(out.dimensions(), (80, 60));
        assert_eq!(out.get_pixel(40, 30), &Rgba([40, 80, 120, 255]));
    }

    #[test]
    fn a_degenerate_quad_has_no_homography() {
        let img = RgbaImage::new(60, 60);
        let quad = [(5.0, 5.0), (5.0, 5.0), (5.0, 5.0), (40.0, 2.0)];
        let err = unwarp_quad_rgba(&img, &quad, 10, 10).unwrap_err();
        assert!(err.to_string().starts_with("Perspective warp error"));
    }

    /// A one-pixel bright outline: `ContourFinder` sees it as a single large loop.
    fn outlined(w: u32, h: u32, inset: u32) -> RgbaImage {
        let mut img = RgbaImage::from_pixel(w, h, Rgba([0, 0, 0, 255]));
        let rect = imageproc::rect::Rect::at(inset as i32, inset as i32)
            .of_size(w - 2 * inset, h - 2 * inset);
        imageproc::drawing::draw_hollow_rect_mut(&mut img, rect, Rgba([220, 220, 220, 255]));
        img
    }

    #[test]
    fn dewarp_crops_to_an_outlined_page() {
        let mut img = outlined(100, 80, 15);
        auto_dewarp_dominant_quad(&mut img, 0.05).unwrap();
        assert!(img.width() < 100 && img.height() < 80);
    }

    #[test]
    fn dewarp_leaves_a_page_that_fills_the_frame() {
        let mut img = outlined(100, 80, 1);
        auto_dewarp_dominant_quad(&mut img, 0.05).unwrap();
        assert_eq!(img.dimensions(), (100, 80));
    }

    #[test]
    fn collinear_corners_have_no_homography() {
        let img = RgbaImage::new(40, 40);
        let line = [(0.0, 0.0), (10.0, 10.0), (20.0, 20.0), (30.0, 30.0)];
        let err = unwarp_quad_rgba(&img, &line, 8, 8).unwrap_err();
        assert_eq!(
            err.to_string(),
            "Perspective warp error: Homography failed: the quadrilateral is degenerate"
        );
    }

    /// `fg` inside the rectangle inset by `inset`, `bg` around it.
    fn boxed(w: u32, h: u32, inset: u32, (fg, bg): (u8, u8)) -> RgbaImage {
        RgbaImage::from_fn(w, h, |x, y| {
            let inside = x >= inset && x < w - inset && y >= inset && y < h - inset;
            let v = if inside { fg } else { bg };
            Rgba([v, v, v, 255])
        })
    }

    #[rstest::rstest]
    #[case::bright_page_on_a_dark_desk((230, 20))]
    #[case::dark_page_on_white_paper((20, 230))]
    fn the_page_is_the_minority_shape_whatever_its_polarity(#[case] colours: (u8, u8)) {
        let mut img = boxed(100, 80, 15, colours);
        auto_dewarp_dominant_quad(&mut img, 0.05).unwrap();
        assert_eq!(img.dimensions(), (70, 50));
        assert_eq!(img.get_pixel(0, 0)[0], colours.0);
    }

    #[test]
    fn the_largest_of_several_pages_is_chosen() {
        let mut img = RgbaImage::from_pixel(100, 80, Rgba([10, 10, 10, 255]));
        for (x0, y0, x1, y1) in [(10, 10, 60, 50), (70, 50, 95, 75)] {
            for y in y0..y1 {
                for x in x0..x1 {
                    img.put_pixel(x, y, Rgba([240, 240, 240, 255]));
                }
            }
        }
        auto_dewarp_dominant_quad(&mut img, 0.05).unwrap();
        assert_eq!(img.dimensions(), (50, 40));
    }

    /// Reported by docula: a 60x60 sheet on a 100x100 desk used to come back as an 80x80 window that began at the
    /// sheet's corner and kept 20 pixels of desk to the right and below.
    #[test]
    fn the_crop_is_the_page_and_nothing_else() {
        let mut img = RgbaImage::from_pixel(100, 100, Rgba([30, 30, 30, 255]));
        for y in 20..80 {
            for x in 20..80 {
                img.put_pixel(x, y, Rgba([240, 240, 240, 255]));
            }
        }
        auto_dewarp_dominant_quad(&mut img, 0.15).unwrap();
        assert_eq!(img.dimensions(), (60, 60));
        assert!(img.pixels().all(|p| p.0 == [240, 240, 240, 255]));
    }

    #[test]
    fn a_uniform_picture_and_tiny_pictures_are_left_alone() {
        let mut uniform = RgbaImage::from_pixel(60, 60, Rgba([9, 9, 9, 255]));
        auto_dewarp_dominant_quad(&mut uniform, 0.1).unwrap();
        assert_eq!(uniform.dimensions(), (60, 60));
        let mut tiny = RgbaImage::new(5, 5);
        auto_dewarp_dominant_quad(&mut tiny, 0.1).unwrap();
        assert_eq!(tiny.dimensions(), (5, 5));
    }

    #[test]
    fn zero_target_is_rejected() {
        let img = RgbaImage::new(8, 8);
        let quad = [(0.0, 0.0), (7.0, 0.0), (7.0, 7.0), (0.0, 7.0)];
        assert!(unwarp_quad_rgba(&img, &quad, 0, 4).is_err());
    }
}
