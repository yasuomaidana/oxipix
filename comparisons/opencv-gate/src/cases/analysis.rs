//! Kernels that read a picture and return something else.

use super::{Family, Op};
#[allow(unused_imports)]
use super::{count, floats, img, op, rotation};
use crate::inputs::Inputs;

pub const FAMILIES: &[Family] = &[
    #[cfg(feature = "contours")]
    contour,
    #[cfg(feature = "contours")]
    approx,
    #[cfg(feature = "hough")]
    lines,
    #[cfg(all(feature = "canny", feature = "hough"))]
    canny_lines,
    #[cfg(feature = "circles")]
    circles,
    #[cfg(feature = "template")]
    matching,
    #[cfg(feature = "distance")]
    distances,
    #[cfg(feature = "fast")]
    corners,
];

#[cfg(feature = "contours")]
fn contour(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::contours::{Retrieval, find_contours};
    let (name, mode) = match kernel {
        "contours_external" => ("blobs", Retrieval::External),
        "contours_tree" => ("blobs", Retrieval::Tree),
        "contours_dense" => ("dense", Retrieval::Tree),
        _ => return None,
    };
    let m = i.gray(name);
    Some(op(move || find_contours(&m, mode), |c| count(c.len())))
}

#[cfg(feature = "contours")]
fn approx(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::contours::{Retrieval, approx_poly_dp, find_contours};
    let name = match kernel {
        "approx_poly" => "blobs",
        "approx_poly_dense" => "dense",
        _ => return None,
    };
    let found = find_contours(&i.gray(name), Retrieval::External);
    Some(op(
        move || {
            found
                .iter()
                .map(|c| approx_poly_dp(&c.points, 2.0, true).len())
                .sum::<usize>()
        },
        |&n| count(n),
    ))
}

#[cfg(feature = "hough")]
fn lines(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::hough::hough_lines;
    (kernel == "hough_lines").then(|| {
        let s = i.gray("edges");
        op(move || hough_lines(&s, 150), |l| count(l.len()))
    })
}

#[cfg(all(feature = "canny", feature = "hough"))]
fn canny_lines(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::{canny::canny, hough::hough_lines};
    (kernel == "canny_hough").then(|| {
        let s = i.gray("gray");
        op(
            move || hough_lines(&canny(&s, 50.0, 150.0), 150),
            |l| count(l.len()),
        )
    })
}

#[cfg(feature = "circles")]
fn circles(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::hough::{CircleParams, hough_circles};
    (kernel == "hough_circles").then(|| {
        let s = i.gray("coins");
        let p = CircleParams {
            min_radius: 15,
            max_radius: 40,
            min_distance: 20.0,
            canny_high: 150.0,
            votes: 25,
        };
        op(move || hough_circles(&s, &p), |c| count(c.len()))
    })
}

#[cfg(feature = "template")]
fn matching(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::template;
    let side = match kernel {
        "match_t40" => 40,
        "match_t128" => 128,
        _ => return None,
    };
    let s = i.gray("gray");
    let t = image::imageops::crop_imm(&s, i.w / 3, i.h / 3, side, side).to_image();
    Some(op(
        move || template::match_template(&s, &t, template::Method::Sse).expect("fits"),
        |m| floats(m.width(), m.height(), m.as_raw()),
    ))
}

#[cfg(feature = "distance")]
fn distances(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::distance;
    let name = match kernel {
        "distance_coins" => "mask",
        "distance_blobs" => "blobs",
        _ => return None,
    };
    let (s, w, h) = (i.gray(name), i.w, i.h);
    Some(op(
        move || distance::euclidean(&s),
        move |d| floats(w, h, d),
    ))
}

#[cfg(feature = "fast")]
fn corners(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::features;
    (kernel == "fast").then(|| {
        let s = i.gray("gray");
        op(move || features::fast(&s, 30, true), |c| count(c.len()))
    })
}
