//! Contour boundary tracing, polyline simplification, and SVG path synthesis.

use crate::polygon::Simplifier;
use image::{GrayImage, RgbaImage};
use oxipix_core::luma::rgba_to_luma_vec;
use oxipix_imgproc::contours::{Retrieval, find_contours};
use oxipix_imgproc::threshold::histogram;

/// Single vectorized contour path.
#[derive(Debug, Clone, PartialEq)]
pub struct SvgVectorPath {
    /// Control and vertex points along the traced contour.
    pub points: Vec<(f32, f32)>,
    /// Whether the contour forms a closed geometric loop.
    pub is_closed: bool,
}

impl SvgVectorPath {
    /// Serializes this vectorized contour into an SVG path specification `d="..."`.
    #[must_use]
    pub fn to_svg_path_data(&self) -> String {
        if self.points.is_empty() {
            return String::new();
        }

        let mut d = String::new();
        for (i, pt) in self.points.iter().enumerate() {
            if i == 0 {
                d.push_str(&format!("M {:.2} {:.2}", pt.0, pt.1));
            } else {
                d.push_str(&format!(" L {:.2} {:.2}", pt.0, pt.1));
            }
        }

        if self.is_closed {
            d.push_str(" Z");
        }

        d
    }
}

/// Vectorized graphic representation containing traced contour paths.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorizedGraphic {
    /// Pixel width of original raster.
    pub width: u32,
    /// Pixel height of original raster.
    pub height: u32,
    /// Vectorized SVG paths.
    pub paths: Vec<SvgVectorPath>,
}

impl VectorizedGraphic {
    /// Synthesizes a standalone SVG document representation.
    #[must_use]
    pub fn to_svg_string(&self) -> String {
        let mut svg = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}">"#,
            self.width, self.height
        );
        svg.push('\n');

        for path in &self.paths {
            let d = path.to_svg_path_data();
            if !d.is_empty() {
                svg.push_str(&format!(
                    r#"  <path d="{d}" fill="none" stroke="black" stroke-width="1.5" />"#
                ));
                svg.push('\n');
            }
        }

        svg.push_str("</svg>");
        svg
    }
}

/// Operational parameters for vectorization.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorizeConfig {
    /// Target grid downsampling factor for contour extraction (default: 4.0). Below 1, and NaN, count as 1.
    pub grid_step: f32,
    /// Simplification tolerance (epsilon in pixels, default: 2.0). Negative values and NaN count as 0.
    pub rdp_epsilon: f32,
}

impl Default for VectorizeConfig {
    fn default() -> Self {
        Self {
            grid_step: 4.0,
            rdp_epsilon: 2.0,
        }
    }
}

/// Vectorizes an RGBA image: the outlines of its dark shapes, and of the holes in them, as closed polygons.
///
/// Every `grid_step`-th pixel at or below the [`otsu_threshold`] is ink. The outlines are those of
/// [`trace_moore_neighbor_contours`], simplified by [`approx_closed_polygon`](crate::approx_closed_polygon) with a
/// tolerance of `rdp_epsilon` pixels of the image. Polygons of fewer than three points are left out: dots, and straight
/// lines one cell wide.
#[must_use]
pub fn vectorize_rgba_to_svg(img: &RgbaImage, config: VectorizeConfig) -> VectorizedGraphic {
    let (width, height) = img.dimensions();
    if width == 0 || height == 0 {
        return VectorizedGraphic {
            width,
            height,
            paths: Vec::new(),
        };
    }

    let gray = rgba_to_luma_vec(img);

    let thresh = otsu_threshold(&gray);
    let step = config.grid_step.max(1.0);
    let grid_w = ((width as f32 / step).ceil() as usize).max(1);
    let grid_h = ((height as f32 / step).ceil() as usize).max(1);

    let mut grid = vec![0u8; grid_w * grid_h];
    for (gy, row) in grid.chunks_exact_mut(grid_w).enumerate() {
        let py = ((gy as f32 * step) as u32).min(height - 1) as usize;
        let line = &gray[py * width as usize..][..width as usize];
        for (gx, cell) in row.iter_mut().enumerate() {
            let px = ((gx as f32 * step) as u32).min(width - 1) as usize;
            *cell = u8::from(line[px] <= thresh);
        }
    }

    let epsilon = f64::from(config.rdp_epsilon) / f64::from(step);
    let mut simplifier = Simplifier::default();
    let mut paths = Vec::new();
    for border in borders(grid, grid_w, grid_h) {
        let polygon = simplifier.simplify(&border, epsilon);
        if polygon.len() >= 3 {
            paths.push(SvgVectorPath {
                points: to_pixels(polygon, (step, step)),
                is_closed: true,
            });
        }
    }

    VectorizedGraphic {
        width,
        height,
        paths,
    }
}

/// Calculates the optimal global binarization threshold via Otsu's method.
#[must_use]
pub fn otsu_threshold(gray: &[u8]) -> u8 {
    if gray.is_empty() {
        return 128;
    }

    // The counters of `histogram` have 32 bits.
    let mut hist = [0u64; 256];
    for part in gray.chunks(u32::MAX as usize) {
        for (total, count) in hist.iter_mut().zip(histogram(part)) {
            *total += u64::from(count);
        }
    }

    let total = gray.len() as f64;
    let mut sum = 0.0;
    for (t, count) in hist.iter().enumerate() {
        sum += (t as f64) * (*count as f64);
    }

    let mut sum_b = 0.0;
    let mut w_b = 0.0;
    let mut max_variance = 0.0;
    let mut best_thresh = 128u8;

    for (t, count) in hist.iter().enumerate() {
        w_b += *count as f64;
        if w_b == 0.0 {
            continue;
        }
        let w_f = total - w_b;
        if w_f == 0.0 {
            break;
        }

        sum_b += (t as f64) * (*count as f64);
        let m_b = sum_b / w_b;
        let m_f = (sum - sum_b) / w_f;

        let between_variance = w_b * w_f * (m_b - m_f) * (m_b - m_f);
        if between_variance > max_variance {
            max_variance = between_variance;
            best_thresh = t as u8;
        }
    }

    best_thresh
}

/// The borders of the set cells of a row-major grid in the order OpenCV follows them, in raster order of their first
/// cells.
fn borders(cells: Vec<u8>, width: usize, height: usize) -> impl Iterator<Item = Vec<(i32, i32)>> {
    let side = |cells: usize| u32::try_from(cells).expect("a grid side within u32");
    let grid = GrayImage::from_raw(side(width), side(height), cells).expect("one byte per cell");
    let found = find_contours(&grid, Retrieval::Tree);
    found.into_iter().map(|contour| contour.points)
}

/// Grid positions in the pixels of the picture, `(sx, sy)` per cell.
fn to_pixels(points: &[(i32, i32)], (sx, sy): (f32, f32)) -> Vec<(f32, f32)> {
    let scale = |&(x, y): &(i32, i32)| (x as f32 * sx, y as f32 * sy);
    points.iter().map(scale).collect()
}

/// Traces every outline of the set cells of a row-major grid of `gw` by `gh` cells, those of holes too. A cell at
/// `(x, y)` gives the point `(x * sx, y * sy)`.
///
/// The outlines are the ones of OpenCV's `findContours` with `RETR_LIST` and `CHAIN_APPROX_NONE`: the same points from
/// the same first one in the same direction. Only the list runs the other way, from the top of the grid to the bottom.
/// The points of a hole are the cells around it. A single cell is an outline of one point, and a line one cell wide is
/// followed there and back. Cells that touch at a corner belong together.
///
/// # Panics
///
/// If `grid` has fewer than `gw * gh` cells, or if a side does not fit `u32`.
#[must_use]
pub fn trace_moore_neighbor_contours(
    grid: &[bool],
    gw: usize,
    gh: usize,
    sx: f32,
    sy: f32,
) -> Vec<Vec<(f32, f32)>> {
    let cells = grid[..gw * gh].iter().map(|&set| u8::from(set)).collect();
    borders(cells, gw, gh)
        .map(|points| to_pixels(&points, (sx, sy)))
        .collect()
}

/// Simplifies an open chain of 2D points using the Ramer-Douglas-Peucker (RDP) algorithm. Both ends stay.
///
/// For closed contours use [`approx_closed_polygon`](crate::approx_closed_polygon).
#[must_use]
pub fn simplify_rdp(points: &[(f32, f32)], epsilon: f32) -> Vec<(f32, f32)> {
    if points.len() <= 2 {
        return points.to_vec();
    }

    let mut max_dist = 0.0f32;
    let mut index = 0usize;
    let start = points[0];
    let end = points[points.len() - 1];

    for (i, &pt) in points.iter().enumerate().skip(1).take(points.len() - 2) {
        let dist = perpendicular_distance(pt, start, end);
        if dist > max_dist {
            max_dist = dist;
            index = i;
        }
    }

    if max_dist > epsilon {
        let mut rec1 = simplify_rdp(&points[0..=index], epsilon);
        let rec2 = simplify_rdp(&points[index..], epsilon);
        rec1.pop();
        rec1.extend(rec2);
        rec1
    } else {
        vec![start, end]
    }
}

/// Distance from point `pt` to the infinite line through `l1` and `l2`, or to `l1` when the two are the same point.
#[must_use]
pub fn perpendicular_distance(pt: (f32, f32), l1: (f32, f32), l2: (f32, f32)) -> f32 {
    let dx = l2.0 - l1.0;
    let dy = l2.1 - l1.1;
    let line_len_sq = dx * dx + dy * dy;

    if line_len_sq < 1e-6 {
        let px = pt.0 - l1.0;
        let py = pt.1 - l1.1;
        return (px * px + py * py).sqrt();
    }

    let num = ((l2.0 - l1.0) * (l1.1 - pt.1) - (l1.0 - pt.0) * (l2.1 - l1.1)).abs();
    num / line_len_sq.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;
    use rstest::rstest;

    fn square_on_white() -> RgbaImage {
        RgbaImage::from_fn(64, 64, |x, y| {
            if (16..48).contains(&x) && (16..48).contains(&y) {
                Rgba([0, 0, 0, 255])
            } else {
                Rgba([255, 255, 255, 255])
            }
        })
    }

    #[test]
    fn otsu_separates_two_levels() {
        let mut gray = vec![20u8; 500];
        gray.extend(vec![220u8; 500]);
        let t = otsu_threshold(&gray);
        assert!((20..220).contains(&t), "threshold {t}");
        assert_eq!(otsu_threshold(&[]), 128);
    }

    #[test]
    fn square_is_traced_to_one_closed_path() {
        let g = vectorize_rgba_to_svg(
            &square_on_white(),
            VectorizeConfig {
                grid_step: 1.0,
                rdp_epsilon: 1.5,
            },
        );
        assert_eq!(g.paths.len(), 1);
        assert!(g.paths[0].is_closed);
        assert!(g.paths[0].points.len() <= 8, "RDP should reduce a square");
        assert!(g.to_svg_string().contains("<path"));
    }

    /// The ends of an open line stay, even where they meet.
    #[rstest]
    #[case::collinear(&[(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (3.0, 0.0)], 0.1, &[(0.0, 0.0), (3.0, 0.0)])]
    #[case::bent(&[(0.0, 0.0), (2.0, 0.1), (4.0, 0.0), (4.0, 3.0)], 0.5, &[(0.0, 0.0), (4.0, 0.0), (4.0, 3.0)])]
    #[case::ends_meet(&[(0.0, 0.0), (3.0, 4.0), (0.0, 0.0)], 4.9, &[(0.0, 0.0), (3.0, 4.0), (0.0, 0.0)])]
    #[case::two_points(&[(0.0, 0.0), (9.0, 9.0)], 1.0, &[(0.0, 0.0), (9.0, 9.0)])]
    fn rdp_keeps_the_bends_of_an_open_line(
        #[case] line: &[(f32, f32)],
        #[case] epsilon: f32,
        #[case] want: &[(f32, f32)],
    ) {
        assert_eq!(simplify_rdp(line, epsilon), want);
    }

    #[test]
    fn an_empty_path_serializes_to_nothing_and_is_left_out_of_the_document() {
        let empty = SvgVectorPath {
            points: Vec::new(),
            is_closed: true,
        };
        assert_eq!(empty.to_svg_path_data(), "");
        let graphic = VectorizedGraphic {
            width: 4,
            height: 4,
            paths: vec![empty],
        };
        assert!(!graphic.to_svg_string().contains("<path"));
    }

    #[test]
    fn an_open_path_has_no_close_command() {
        let open = SvgVectorPath {
            points: vec![(0.0, 0.0), (1.5, 2.0)],
            is_closed: false,
        };
        assert_eq!(open.to_svg_path_data(), "M 0.00 0.00 L 1.50 2.00");
    }

    #[test]
    fn a_single_set_cell_is_a_contour_of_one_point_and_no_path() {
        let mut grid = vec![false; 9];
        grid[4] = true;
        let traced = trace_moore_neighbor_contours(&grid, 3, 3, 1.0, 2.0);
        assert_eq!(traced, [[(1.0, 2.0)]]);
        let dot = RgbaImage::from_fn(3, 3, |x, y| {
            Rgba([if (x, y) == (1, 1) { 0 } else { 255 }; 4])
        });
        let config = VectorizeConfig {
            grid_step: 1.0,
            rdp_epsilon: 0.0,
        };
        assert!(vectorize_rgba_to_svg(&dot, config).paths.is_empty());
    }

    #[test]
    fn empty_image_yields_no_paths() {
        let g = vectorize_rgba_to_svg(&RgbaImage::new(0, 0), VectorizeConfig::default());
        assert!(g.paths.is_empty());
    }
}
