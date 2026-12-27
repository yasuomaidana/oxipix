//! Kernels on whole pages, one colour plane or one RGBA picture at a time.

use super::{Family, Op};
#[allow(unused_imports)]
use super::{Output, img, op, picture, rows, things, values, warp};
#[allow(unused_imports)]
use crate::compare::Data;
#[allow(unused_imports)]
use crate::found::{Components, Found, Outline};
use crate::inputs::Inputs;

pub const FAMILIES: &[Family] = &[
    #[cfg(feature = "page")]
    |i, kernel| {
        [planes, levels, labels, geometry, hashes]
            .iter()
            .find_map(|family| family(i, kernel))
    },
    #[cfg(feature = "pageresize")]
    enlarged,
    #[cfg(feature = "pagehough")]
    fine_lines,
];

/// Neighbourhood filters on one plane.
#[cfg(feature = "page")]
fn planes(i: &Inputs, kernel: &str) -> Option<Op> {
    use image::GrayImage;
    use oxipix_imgproc::{blur, clahe, median, morph, sharpen};
    let call: fn(&GrayImage) -> GrayImage = match kernel {
        "page_box15" => |s| blur::box_blur(s, 15),
        "page_clahe" => |s| clahe::clahe(s, 2.0, (8, 8)),
        "page_median3" => |s| median::median_blur(s, 1),
        "page_open1" => |s| morph::open(s, 1, 1),
        "page_close1" => |s| morph::close(s, 1, 1),
        "page_unsharp" => |s| sharpen::unsharp_mask(s, 1.0, 1.2, 2),
        "page_laplacian" => |s| sharpen::laplacian_sharpen(s, 0.5),
        _ => return None,
    };
    let s = i.gray("page");
    Some(img(move || call(&s)))
}

/// Grey conversion and global thresholds.
#[cfg(feature = "page")]
fn levels(i: &Inputs, kernel: &str) -> Option<Op> {
    use image::GrayImage;
    use oxipix_imgproc::threshold::{otsu_level, threshold_binary};
    let (w, h) = (i.w, i.h);
    match kernel {
        "page_gray" => {
            let s = i.rgba("page_rgba");
            Some(img(move || {
                GrayImage::from_raw(w, h, oxipix_core::luma::rgba_to_luma_vec(&s)).expect("size")
            }))
        }
        "page_otsu" => {
            let s = i.gray("page");
            Some(img(move || threshold_binary(&s, otsu_level(&s))))
        }
        "page_otsu_level" => {
            let s = i.gray("page");
            Some(op(move || otsu_level(&s), |&v| values(&[f64::from(v)])))
        }
        _ => None,
    }
}

/// Things found in a mask.
#[cfg(feature = "page")]
fn labels(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::components::{Connectivity, connected_components_with_stats};
    use oxipix_imgproc::contours::{Retrieval, bounding_rect, contour_area, find_contours};
    use oxipix_imgproc::hough::hough_lines;
    let components = |name: &str, connectivity| {
        let s = i.gray(name);
        op(
            move || connected_components_with_stats(&s, connectivity),
            |(labels, stats)| {
                let stats = stats.iter().map(|c| {
                    let (x, y, w, h) = c.bbox;
                    let [x, y, w, h, area] = [x, y, w, h, c.area].map(f64::from);
                    let (cx, cy) = (f64::from(c.centroid.0), f64::from(c.centroid.1));
                    [x, y, w, h, area, cx, cy]
                });
                things(Found::Components(Components {
                    labels: labels.clone(),
                    stats: stats.collect(),
                }))
            },
        )
    };
    let measured = |points: &[(i32, i32)]| {
        let (x0, y0, x1, y1) = bounding_rect(points).expect("a contour has points");
        let [x0, y0, x1, y1] = [x0, y0, x1, y1].map(f64::from);
        [contour_area(points), x0, y0, x1 - x0 + 1.0, y1 - y0 + 1.0]
    };
    let s = i.gray("text");
    Some(match kernel {
        "page_components4" => components("text", Connectivity::Four),
        "page_components8" => components("bright", Connectivity::Eight),
        "page_hough" => op(
            move || hough_lines(&s, 150),
            |l| {
                rows(
                    l.iter()
                        .map(|&(rho, theta)| [f64::from(rho), f64::from(theta).to_degrees()]),
                )
            },
        ),
        "page_contours" => op(
            move || find_contours(&s, Retrieval::External),
            move |found| {
                let outlines = found.iter().map(|c| Outline {
                    measures: measured(&c.points),
                    points: c.points.clone(),
                });
                things(Found::Contours(outlines.collect()))
            },
        ),
        "page_measures" => {
            let found = find_contours(&s, Retrieval::External);
            op(
                move || {
                    found
                        .iter()
                        .map(|c| measured(&c.points))
                        .collect::<Vec<_>>()
                },
                |m| rows(m.iter().copied()),
            )
        }
        _ => return None,
    })
}

/// Rotation by a small skew and lens correction.
#[cfg(feature = "page")]
fn geometry(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::undistort::{Distortion, Intrinsics, undistort};
    use oxipix_imgproc::warp::warp_affine;
    let (w, h) = (i.w, i.h);
    match kernel {
        "page_skew" => {
            let (sin, cos) = 2.3f32.to_radians().sin_cos();
            let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
            let (dx, dy) = (cx - cos * cx + sin * cy, cy - sin * cx - cos * cy);
            let s = i.rgba("page_rgba");
            let inverse = [cos, -sin, dx, sin, cos, dy];
            let [a, b, c, d, e, f] = inverse.map(f64::from);
            Some(warp(
                (w, h),
                move || warp_affine(&s, &inverse, (w, h)),
                move |(x, y)| (a * x + b * y + c, d * x + e * y + f),
            ))
        }
        "page_undistort" => {
            let s = i.rgba("page_rgba");
            let camera = Intrinsics::from_fov(w, h, 65f32.to_radians());
            let lens = Distortion::barrel(0.15);
            let (fx, fy) = (f64::from(camera.fx), f64::from(camera.fy));
            let (cx, cy) = (f64::from(camera.cx), f64::from(camera.cy));
            let seen = move |(x, y): (f64, f64)| {
                let (u, v) = lens.distort(((x - cx) / fx) as f32, ((y - cy) / fy) as f32);
                (f64::from(u) * fx + cx, f64::from(v) * fy + cy)
            };
            Some(warp(
                (w, h),
                move || undistort(&s, &camera, &Distortion::barrel(0.15)),
                seen,
            ))
        }
        _ => None,
    }
}

/// Lines in steps of a tenth of a degree, up to 45 degrees off both axes, with their votes.
#[cfg(feature = "pagehough")]
fn fine_lines(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::hough::{LineParams, hough_lines_with};
    use std::f64::consts::PI;
    if kernel != "page_hough_fine" {
        return None;
    }
    let s = i.gray("text_edges");
    let params = LineParams {
        rho: 1.0,
        theta: PI / 1800.0,
        min_theta: -PI / 4.0,
        max_theta: 3.0 * PI / 4.0,
        threshold: i.w / 8,
    };
    Some(op(
        move || hough_lines_with(&s, &params).expect("valid steps"),
        |lines| {
            rows(lines.iter().map(|l| {
                let degrees = f64::from(l.theta).to_degrees();
                [f64::from(l.rho), degrees, f64::from(l.votes)]
            }))
        },
    ))
}

/// `page_resize_<num>_<den>`: bilinear, RGBA.
#[cfg(feature = "pageresize")]
fn enlarged(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};
    let (num, den) = kernel.strip_prefix("page_resize_")?.split_once('_')?;
    let scaled = |v: u32| Some(v * num.parse::<u32>().ok()? / den.parse::<u32>().ok()?);
    let (w, h) = (scaled(i.w)?, scaled(i.h)?);
    let compat = if cfg!(target_arch = "x86_64") {
        ResizeCompat::Portable
    } else {
        ResizeCompat::KleidiCv
    };
    let s = i.rgba("page_rgba");
    Some(img(move || resize(&s, w, h, compat)))
}

/// Perceptual hashes, compared bit by bit: 0 or 255, because a wrong bit is not a small difference.
#[cfg(feature = "page")]
fn hashes(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::hash::{dhash, phash};
    let call = match kernel {
        "page_phash" => phash,
        "page_dhash" => dhash,
        _ => return None,
    };
    let s = i.gray("page");
    Some(op(
        move || call(&s),
        |&bits| Output {
            digest: (64.0, 1.0, 0.0),
            data: Data::Bytes((0..64).map(|k| (bits >> k & 1) as u8 * 255).collect()),
        },
    ))
}
