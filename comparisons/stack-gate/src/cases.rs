//! The `oxipix` side of every probe. Kernel names and parameters match `gate.cpp`.

use crate::inputs::Inputs;
use image::{ImageBuffer, Pixel, RgbaImage, imageops};
use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};
use oxipix_imgproc::{
    arith, bilateral, blur, canny, clahe, contours, distance, equalize, features, filter2d, gradient, hough, median,
    morph, pyramid, quality, sharpen, template, threshold, undistort, warp,
};
use std::hint::black_box;

pub type Digest = (f64, f64, f64);
pub type Op = Box<dyn FnMut(bool) -> Option<Digest> + Send>;

fn op<T>(mut call: impl FnMut() -> T + Send + 'static, digest: impl Fn(&T) -> Digest + Send + 'static) -> Op {
    Box::new(move |want| {
        let out = black_box(call());
        want.then(|| digest(&out))
    })
}

fn img<P: Pixel<Subpixel = u8> + 'static>(call: impl FnMut() -> ImageBuffer<P, Vec<u8>> + Send + 'static) -> Op
where
    ImageBuffer<P, Vec<u8>>: Send,
{
    op(call, |o| {
        let raw = o.as_raw();
        let sum: u64 = raw.iter().map(|&v| u64::from(v)).sum();
        (f64::from(o.width()), f64::from(o.height()), sum as f64 / raw.len() as f64)
    })
}

fn count(n: usize) -> Digest {
    (n as f64, 1.0, 0.0)
}

fn floats(w: u32, h: u32, v: &[f32]) -> Digest {
    (f64::from(w), f64::from(h), v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64)
}

fn rotation(w: u32, h: u32) -> [f32; 6] {
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let (s, c) = (-30.0f32.to_radians()).sin_cos();
    let k = 1.0 / 0.6;
    [c * k, -s * k, cx - (c * cx - s * cy) * k, s * k, c * k, cy - (s * cx + c * cy) * k]
}

fn perspective(w: u32, h: u32) -> [f32; 9] {
    let (w, h) = (w as f32 - 1.0, h as f32 - 1.0);
    let page = [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)];
    let quad = [(0.05 * w, 0.02 * h), (0.97 * w, 0.0), (w, 0.98 * h), (0.0, h)];
    warp::homography(&page, &quad).expect("homography")
}

fn contour(i: &Inputs, name: &str, mode: contours::Retrieval) -> Op {
    let m = i.gray(name);
    op(move || contours::find_contours(&m, mode), |c| count(c.len()))
}

fn approx(i: &Inputs, name: &str) -> Op {
    let found = contours::find_contours(&i.gray(name), contours::Retrieval::External);
    op(
        move || found.iter().map(|c| contours::approx_poly_dp(&c.points, 2.0, true).len()).sum::<usize>(),
        |&n| count(n),
    )
}

/// `resize_<kleidi|exact>_<num>_<den>_c<1|3>`.
fn resized(i: &Inputs, parts: &[&str]) -> Op {
    let (n, d): (u32, u32) = (parts[2].parse().unwrap(), parts[3].parse().unwrap());
    let (w, h) = (i.w * n / d, i.h * n / d);
    // OpenCV on x86_64 has no KleidiCV: its generic code is the `Portable` mode.
    let compat = match parts[1] {
        "exact" => ResizeCompat::Exact,
        _ if cfg!(target_arch = "x86_64") => ResizeCompat::Portable,
        _ => ResizeCompat::KleidiCv,
    };
    if parts[4] == "c1" {
        let s = i.gray("gray");
        img(move || resize(&s, w, h, compat))
    } else {
        let s = i.rgb("rgb");
        img(move || resize(&s, w, h, compat))
    }
}

/// `morph_<op>_<radius>`.
fn morphed(i: &Inputs, parts: &[&str]) -> Op {
    let r: u32 = parts[2].parse().unwrap();
    let s = i.gray("gray");
    let f = match parts[1] {
        "erode" => morph::erode,
        "dilate" => morph::dilate,
        "open" => morph::open,
        "close" => morph::close,
        "tophat" => morph::top_hat,
        "blackhat" => morph::black_hat,
        "gradient" => morph::gradient,
        other => panic!("morph {other}"),
    };
    img(move || f(&s, r, r))
}

fn red() -> [threshold::HsvRange; 2] {
    let r = |hue_low, hue_high| threshold::HsvRange { hue_low, hue_high, saturation: 128, value: 102 };
    [r(244, 255), r(0, 11)]
}

pub fn build(i: &Inputs, kernel: &str) -> Op {
    let parts: Vec<&str> = kernel.split('_').collect();
    let (w, h) = (i.w, i.h);
    match parts[0] {
        "resize" => return resized(i, &parts),
        "morph" => return morphed(i, &parts),
        _ => {}
    }
    let weighted = |weights: (f32, f32, f32)| {
        let (a, b) = (i.rgb("rgb"), i.rgb("rgb2"));
        img(move || arith::add_weighted(&a, &b, weights).expect("equal sizes"))
    };
    let gray = || i.gray("gray");
    let rgb = || i.rgb("rgb");
    let rgba = || RgbaImage::from_raw(w, h, i.raw("rgba")).expect("size");
    match kernel {
        "add_weighted_general" => weighted((0.6, 0.4, -3.3)),
        "add_weighted_37" => weighted((0.3, 0.7, 0.0)),
        "add_weighted_half" => weighted((0.5, 0.5, 0.0)),
        "convert_scale" => { let s = rgb(); img(move || arith::convert_scale(&s, 1.3, 40.0)) }
        "contours_external" => contour(i, "blobs", contours::Retrieval::External),
        "contours_tree" => contour(i, "blobs", contours::Retrieval::Tree),
        "contours_dense" => contour(i, "dense", contours::Retrieval::Tree),
        "approx_poly" => approx(i, "blobs"),
        "approx_poly_dense" => approx(i, "dense"),
        "gaussian14_gray" => { let s = gray(); img(move || blur::gaussian_blur(&s, 1.4)) }
        "gaussian10_rgb" => { let s = rgb(); img(move || blur::gaussian_blur(&s, 1.0)) }
        "gaussian11r2_rgb" => { let s = rgb(); img(move || blur::gaussian_blur_radius(&s, 1.1, 2)) }
        "canny" => { let s = gray(); img(move || canny::canny(&s, 50.0, 150.0)) }
        "hough_lines" => {
            let s = i.gray("edges");
            op(move || hough::hough_lines(&s, 150), |l| count(l.len()))
        }
        "canny_hough" => {
            let s = gray();
            op(move || hough::hough_lines(&canny::canny(&s, 50.0, 150.0), 150), |l| count(l.len()))
        }
        "warp_affine" => { let (s, m) = (rgba(), rotation(w, h)); img(move || warp::warp_affine(&s, &m, (w, h))) }
        "warp_perspective" => { let (s, m) = (rgba(), perspective(w, h)); img(move || warp::warp_perspective(&s, &m, (w, h))) }
        "remap" => {
            let (s, m) = (rgba(), rotation(w, h));
            let map: Vec<(f32, f32)> = (0..h)
                .flat_map(|y| (0..w).map(move |x| (x as f32, y as f32)))
                .map(|(x, y)| (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]))
                .collect();
            img(move || warp::remap(&s, &map, (w, h)))
        }
        "warp_blur" => {
            let (s, m) = (rgba(), rotation(w, h));
            img(move || blur::gaussian_blur(&warp::warp_affine(&s, &m, (w, h)), 1.4))
        }
        "equalize_hist" => { let s = gray(); img(move || equalize::equalize_hist(&s)) }
        "hough_circles" => {
            let s = i.gray("coins");
            let p = hough::CircleParams { min_radius: 15, max_radius: 40, min_distance: 20.0, canny_high: 150.0, votes: 25 };
            op(move || hough::hough_circles(&s, &p), |c| count(c.len()))
        }
        "match_t40" | "match_t128" => {
            let side = if kernel == "match_t40" { 40 } else { 128 };
            let s = gray();
            let t = imageops::crop_imm(&s, w / 3, h / 3, side, side).to_image();
            op(
                move || template::match_template(&s, &t, template::Method::Sse).expect("fits"),
                |m| floats(m.width(), m.height(), m.as_raw()),
            )
        }
        "otsu" => {
            let s = i.gray("coins");
            img(move || threshold::threshold_binary(&s, threshold::otsu_level(&s)))
        }
        "in_range_hsv" => { let s = i.rgb("logo"); img(move || threshold::in_range_hsv(&s, &red())) }
        "filter2d_box_rgb" => { let s = rgb(); img(move || filter2d::filter2d(&s, &[1.0 / 25.0; 25], 5)) }
        "filter2d_box_gray" => { let s = gray(); img(move || filter2d::filter2d(&s, &[1.0 / 25.0; 25], 5)) }
        "filter2d_sharpen_rgb" => {
            let s = rgb();
            img(move || filter2d::filter2d(&s, &[0., -1., 0., -1., 5., -1., 0., -1., 0.], 3))
        }
        "ssim" => {
            let (a, b) = (gray(), i.gray("gray2"));
            op(move || quality::ssim(&a, &b).expect("equal sizes"), |&v| (0.0, 0.0, v))
        }
        "distance_coins" | "distance_blobs" => {
            let s = i.gray(if kernel == "distance_coins" { "mask" } else { "blobs" });
            op(move || distance::euclidean(&s), move |d| floats(w, h, d))
        }
        "bilateral_rgb" => { let s = rgb(); img(move || bilateral::bilateral_filter(&s, 2, 30.0, 2.0)) }
        "bilateral_gray" => { let s = gray(); img(move || bilateral::bilateral_filter(&s, 2, 30.0, 2.0)) }
        "pyrdown_c1" => { let s = gray(); img(move || pyramid::pyr_down(&s)) }
        "pyrdown_c3" => { let s = rgb(); img(move || pyramid::pyr_down(&s)) }
        "pyrup_c3" => { let s = rgb(); img(move || pyramid::pyr_up(&s)) }
        "median3_rgb" => { let s = rgb(); img(move || median::median_blur(&s, 1)) }
        "median5_rgb" => { let s = rgb(); img(move || median::median_blur(&s, 2)) }
        "sobel_x" => { let s = gray(); img(move || gradient::scale_abs(&gradient::sobel_x(&s))) }
        "clahe" => { let s = gray(); img(move || clahe::clahe(&s, 2.0, (8, 8))) }
        "unsharp" => { let s = gray(); img(move || sharpen::unsharp_mask(&s, 1.5, 1.0, 0)) }
        "laplaciansharpen" => { let s = gray(); img(move || sharpen::laplacian_sharpen(&s, 1.0)) }
        "fast" => { let s = gray(); op(move || features::fast(&s, 30, true), |c| count(c.len())) }
        "undistort" => {
            let s = rgba();
            let k = undistort::Intrinsics { fx: w as f32, fy: w as f32, cx: w as f32 / 2.0, cy: h as f32 / 2.0 };
            img(move || undistort::undistort(&s, &k, &undistort::Distortion::barrel(0.15)))
        }
        other => panic!("unknown kernel {other}"),
    }
}
