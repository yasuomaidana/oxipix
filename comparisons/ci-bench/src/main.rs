//! oxipix against OpenCV on procedural pictures: interleaved rounds, one thread and all threads.
//!
//! Usage: `ci-bench <out.csv> [rounds]`. Every cell is the minimum over the rounds of the minimum of a few batched
//! samples; the ratio is `r = oxipix / OpenCV`. Both sides allocate a fresh output per call.

use image::{GrayImage, Luma, Rgb, RgbImage};
use opencv::core::{self, Mat, Point, Size};
use opencv::imgproc;
use opencv::prelude::*;
use oxipix::imgproc::color::{arith, equalize, quality, threshold};
use oxipix::imgproc::detect::{canny, hough, template};
use oxipix::imgproc::filter::{bilateral, blur, filter2d, median, morph, pyramid};
use oxipix::imgproc::geometry::{resize, warp};
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

type Res<T> = opencv::Result<T>;
type Op<'a> = Box<dyn FnMut() + Send + 'a>;
type CvOp<'a> = Box<dyn FnMut() + 'a>;

struct Scene {
    gray: GrayImage,
    gray2: GrayImage,
    rgb: RgbImage,
    rgb2: RgbImage,
    tmpl: GrayImage,
}

fn scene(w: u32, h: u32) -> Scene {
    let mut s = 12345u32;
    let mut noise = move || {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (s >> 28) as i32 // 0..15
    };
    // Smooth ramp, rings of radius 18, 24 or 30 on a 64 px grid, and a little noise.
    let mut pix = |x: u32, y: u32, k: i32| -> u8 {
        let (gx, gy) = ((x / 64) as i32, (y / 64) as i32);
        let (cx, cy) = (gx * 64 + 32, gy * 64 + 32);
        let r = 18.0 + ((gx + gy) % 3) as f32 * 6.0;
        let d = (((x as i32 - cx).pow(2) + (y as i32 - cy).pow(2)) as f32).sqrt();
        let ring = if (d - r).abs() <= 2.0 { 110 } else { 0 };
        let ramp = 40 + (x * 90 / w) as i32 + (y * 30 / h) as i32;
        (ramp + ring + noise() + k).clamp(0, 255) as u8
    };
    let gray = GrayImage::from_fn(w, h, |x, y| Luma([pix(x, y, 0)]));
    let gray2 = GrayImage::from_fn(w, h, |x, y| Luma([pix(x, y, 5)]));
    let rgb = RgbImage::from_fn(w, h, |x, y| Rgb([pix(x, y, 0), pix(x, y, 9), pix(x, y, 18)]));
    let rgb2 = RgbImage::from_fn(w, h, |x, y| Rgb([pix(x, y, 3), pix(x, y, 6), pix(x, y, 30)]));
    let tmpl = GrayImage::from_fn(32, 32, |x, y| *gray.get_pixel(w / 3 + x, h / 3 + y));
    Scene { gray, gray2, rgb, rgb2, tmpl }
}

fn gray_mat(i: &GrayImage) -> Res<Mat> {
    Mat::new_rows_cols_with_data(i.height() as i32, i.width() as i32, i.as_raw())?.try_clone()
}
fn rgb_mat(i: &RgbImage) -> Res<Mat> {
    Mat::new_rows_cols_with_data(i.height() as i32, i.width() as i32 * 3, i.as_raw())?
        .reshape(3, i.height() as i32)?
        .try_clone()
}
fn f32_mat(v: &[f32], rows: i32) -> Res<Mat> {
    Mat::from_slice(v)?.reshape(1, rows)?.try_clone()
}

fn rotation_map(size: (u32, u32), degrees: f32, scale: f32) -> [f32; 6] {
    let (cx, cy) = (size.0 as f32 / 2.0, size.1 as f32 / 2.0);
    let (s, c) = (-degrees.to_radians()).sin_cos();
    let k = 1.0 / scale;
    [c * k, -s * k, cx - (c * cx - s * cy) * k, s * k, c * k, cy - (s * cx + c * cy) * k]
}

fn ssim_cv(a: &Mat, b: &Mat) -> Res<f64> {
    let (c1, c2) = (6.5025, 58.5225);
    let (mut i1, mut i2) = (Mat::default(), Mat::default());
    a.convert_to(&mut i1, core::CV_32F, 1.0, 0.0)?;
    b.convert_to(&mut i2, core::CV_32F, 1.0, 0.0)?;
    let mul = |x: &Mat, y: &Mat| -> Res<Mat> {
        let mut o = Mat::default();
        core::multiply(x, y, &mut o, 1.0, -1)?;
        Ok(o)
    };
    let g = |x: &Mat| -> Res<Mat> {
        let mut o = Mat::default();
        imgproc::gaussian_blur_def(x, &mut o, Size::new(11, 11), 1.5)?;
        Ok(o)
    };
    let sub = |x: &Mat, y: &Mat| -> Res<Mat> {
        let mut o = Mat::default();
        core::subtract(x, y, &mut o, &core::no_array(), -1)?;
        Ok(o)
    };
    let add = |x: &Mat, y: &Mat| -> Res<Mat> {
        let mut o = Mat::default();
        core::add(x, y, &mut o, &core::no_array(), -1)?;
        Ok(o)
    };
    let affine = |x: &Mat, k: f64, c: f64| -> Res<Mat> {
        let mut o = Mat::default();
        x.convert_to(&mut o, -1, k, c)?;
        Ok(o)
    };
    let (mu1, mu2) = (g(&i1)?, g(&i2)?);
    let (mu1_2, mu2_2, mu12) = (mul(&mu1, &mu1)?, mul(&mu2, &mu2)?, mul(&mu1, &mu2)?);
    let s1 = sub(&g(&mul(&i1, &i1)?)?, &mu1_2)?;
    let s2 = sub(&g(&mul(&i2, &i2)?)?, &mu2_2)?;
    let s12 = sub(&g(&mul(&i1, &i2)?)?, &mu12)?;
    let t3 = mul(&affine(&mu12, 2.0, c1)?, &affine(&s12, 2.0, c2)?)?;
    let t1 = mul(&affine(&add(&mu1_2, &mu2_2)?, 1.0, c1)?, &affine(&add(&s1, &s2)?, 1.0, c2)?)?;
    let mut map = Mat::default();
    core::divide2(&t3, &t1, &mut map, 1.0, -1)?;
    Ok(core::mean(&map, &core::no_array())?[0])
}

/// The pair of closures of one operation: oxipix (Send, run inside the one-thread pool) and OpenCV.
struct Pair<'a> {
    oxi: Op<'a>,
    cv: CvOp<'a>,
}

fn pair<'a>(oxi: impl FnMut() + Send + 'a, cv: impl FnMut() + 'a) -> Pair<'a> {
    Pair { oxi: Box::new(oxi), cv: Box::new(cv) }
}

/// The operations, in the order of the output.
const OPS: &[&str] = &[
    "pyr_down", "resize_x0.5", "resize_x2", "median_3x3", "median_5x5", "remap", "convert_scale", "add_weighted",
    "erode_r5", "dilate_r5", "top_hat_r5", "erode_r10", "dilate_r10", "top_hat_r10", "erode_r15", "dilate_r15",
    "top_hat_r15", "warp_affine", "warp_perspective", "otsu_threshold", "equalize_hist", "filter2d_5x5",
    "match_template", "hough_circles", "canny", "gaussian_blur", "bilateral", "ssim",
];

fn build<'a>(name: &str, s: &'a Scene) -> Res<Pair<'a>> {
    let (w, h) = s.gray.dimensions();
    let (g, rgb) = (gray_mat(&s.gray)?, rgb_mat(&s.rgb)?);
    let (g2, rgb2) = (gray_mat(&s.gray2)?, rgb_mat(&s.rgb2)?);
    let ci = |r: u32| r as i32 * 2 + 1;
    let hat = |r: u32| -> Res<(Mat, Mat)> {
        let k = imgproc::get_structuring_element(imgproc::MORPH_RECT, Size::new(ci(r), ci(r)), Point::new(-1, -1))?;
        Ok((k.clone(), k))
    };
    let affine = rotation_map((w, h), 30.0, 0.6);
    let page = [(0.0, 0.0), (w as f32 - 1.0, 0.0), (w as f32 - 1.0, h as f32 - 1.0), (0.0, h as f32 - 1.0)];
    let (fw, fh) = (w as f32 - 1.0, h as f32 - 1.0);
    let quad = [(0.05 * fw, 0.02 * fh), (0.97 * fw, 0.0), (fw, 0.98 * fh), (0.0, fh)];
    let hom = warp::homography(&page, &quad).expect("general position");
    Ok(match name {
        "pyr_down" => pair(
            || { black_box(pyramid::pyr_down(&s.rgb)); },
            { let mut o = Mat::default(); move || { imgproc::pyr_down(&rgb, &mut o, Size::default(), core::BORDER_DEFAULT).unwrap(); black_box(&o); } },
        ),
        "resize_x0.5" | "resize_x2" => {
            let (ow, oh) = if name == "resize_x2" { (w * 2, h * 2) } else { (w / 2, h / 2) };
            pair(
                move || { black_box(resize::resize(&s.rgb, ow, oh, resize::ResizeCompat::Portable)); },
                { let mut o = Mat::default(); move || { imgproc::resize(&rgb, &mut o, Size::new(ow as i32, oh as i32), 0.0, 0.0, imgproc::INTER_LINEAR).unwrap(); black_box(&o); } },
            )
        }
        "median_3x3" | "median_5x5" => {
            let r = if name == "median_3x3" { 1 } else { 2 };
            pair(
                move || { black_box(median::median_blur(&s.rgb, r)); },
                { let mut o = Mat::default(); move || { imgproc::median_blur(&rgb, &mut o, (2 * r + 1) as i32).unwrap(); black_box(&o); } },
            )
        }
        "remap" => {
            let map: Vec<(f32, f32)> = (0..h)
                .flat_map(|y| (0..w).map(move |x| (x as f32, y as f32)))
                .map(|(x, y)| (affine[0] * x + affine[1] * y + affine[2], affine[3] * x + affine[4] * y + affine[5]))
                .collect();
            let flat: Vec<f32> = map.iter().flat_map(|&(x, y)| [x, y]).collect();
            let cvmap = Mat::from_slice(&flat)?.reshape(2, h as i32)?.try_clone()?;
            pair(
                move || { black_box(warp::remap(&s.rgb, &map, (w, h))); },
                { let mut o = Mat::default(); move || { imgproc::remap_def(&rgb, &mut o, &cvmap, &core::no_array(), imgproc::INTER_LINEAR).unwrap(); black_box(&o); } },
            )
        }
        "convert_scale" => pair(
            || { black_box(arith::convert_scale(&s.rgb, 1.3, 40.0)); },
            { let mut o = Mat::default(); move || { rgb.convert_to(&mut o, -1, 1.3, 40.0).unwrap(); black_box(&o); } },
        ),
        "add_weighted" => pair(
            || { black_box(arith::add_weighted(&s.rgb, &s.rgb2, (0.5, 0.5, 0.0))); },
            { let mut o = Mat::default(); move || { core::add_weighted(&rgb, 0.5, &rgb2, 0.5, 0.0, &mut o, -1).unwrap(); black_box(&o); } },
        ),
        n if n.starts_with("erode_r") || n.starts_with("dilate_r") || n.starts_with("top_hat_r") => {
            let r: u32 = n.rsplit('r').next().unwrap().parse().unwrap();
            let (k, _) = hat(r)?;
            let border = imgproc::morphology_default_border_value()?;
            let anchor = Point::new(-1, -1);
            if n.starts_with("erode") {
                pair(move || { black_box(morph::erode(&s.gray, r, r)); },
                    { let mut o = Mat::default(); move || { imgproc::erode(&g, &mut o, &k, anchor, 1, core::BORDER_CONSTANT, border).unwrap(); black_box(&o); } })
            } else if n.starts_with("dilate") {
                pair(move || { black_box(morph::dilate(&s.gray, r, r)); },
                    { let mut o = Mat::default(); move || { imgproc::dilate(&g, &mut o, &k, anchor, 1, core::BORDER_CONSTANT, border).unwrap(); black_box(&o); } })
            } else {
                pair(move || { black_box(morph::top_hat(&s.gray, r, r)); },
                    { let mut o = Mat::default(); move || { imgproc::morphology_ex(&g, &mut o, imgproc::MORPH_TOPHAT, &k, anchor, 1, core::BORDER_CONSTANT, border).unwrap(); black_box(&o); } })
            }
        }
        "warp_affine" => {
            let m = f32_mat(&affine, 2)?;
            pair(
                move || { black_box(warp::warp_affine(&s.rgb, &affine, (w, h))); },
                { let mut o = Mat::default(); move || { imgproc::warp_affine_def(&rgb, &mut o, &m, Size::new(w as i32, h as i32)).unwrap(); black_box(&o); } },
            )
        }
        "warp_perspective" => {
            let m = f32_mat(&hom, 3)?;
            pair(
                move || { black_box(warp::warp_perspective(&s.rgb, &hom, (w, h))); },
                { let mut o = Mat::default(); move || { imgproc::warp_perspective_def(&rgb, &mut o, &m, Size::new(w as i32, h as i32)).unwrap(); black_box(&o); } },
            )
        }
        "otsu_threshold" => pair(
            || { black_box(threshold::threshold_binary(&s.gray, threshold::otsu_level(&s.gray))); },
            { let mut o = Mat::default(); move || { imgproc::threshold(&g, &mut o, 0.0, 255.0, imgproc::THRESH_BINARY | imgproc::THRESH_OTSU).unwrap(); black_box(&o); } },
        ),
        "equalize_hist" => pair(
            || { black_box(equalize::equalize_hist(&s.gray)); },
            { let mut o = Mat::default(); move || { imgproc::equalize_hist(&g, &mut o).unwrap(); black_box(&o); } },
        ),
        "filter2d_5x5" => {
            let k = f32_mat(&[1.0 / 25.0; 25], 5)?;
            pair(
                || { black_box(filter2d::filter2d(&s.rgb, &[1.0 / 25.0; 25], 5)); },
                { let mut o = Mat::default(); move || { imgproc::filter_2d(&rgb, &mut o, -1, &k, Point::new(-1, -1), 0.0, core::BORDER_DEFAULT).unwrap(); black_box(&o); } },
            )
        }
        "match_template" => {
            let t = gray_mat(&s.tmpl)?;
            pair(
                || { black_box(template::match_template(&s.gray, &s.tmpl, template::Method::Sse)); },
                { let mut o = Mat::default(); move || { imgproc::match_template(&g, &t, &mut o, imgproc::TM_SQDIFF, &core::no_array()).unwrap(); black_box(&o); } },
            )
        }
        "hough_circles" => pair(
            || { black_box(hough::hough_circles(&s.gray, &hough::CircleParams { min_radius: 15, max_radius: 40, min_distance: 20.0, canny_high: 150.0, votes: 25 })); },
            { let mut o = Mat::default(); move || { imgproc::hough_circles(&g, &mut o, imgproc::HOUGH_GRADIENT, 1.0, 20.0, 150.0, 25.0, 15, 40).unwrap(); black_box(&o); } },
        ),
        "canny" => pair(
            || { black_box(canny::canny(&s.gray, 50.0, 150.0)); },
            { let mut o = Mat::default(); move || { imgproc::canny(&g, &mut o, 50.0, 150.0, 3, false).unwrap(); black_box(&o); } },
        ),
        "gaussian_blur" => pair(
            || { black_box(blur::gaussian_blur_radius(&s.rgb, 1.1, 2)); },
            { let mut o = Mat::default(); move || { imgproc::gaussian_blur_def(&rgb, &mut o, Size::new(5, 5), 1.1).unwrap(); black_box(&o); } },
        ),
        "bilateral" => pair(
            || { black_box(bilateral::bilateral_filter(&s.rgb, 2, 30.0, 2.0)); },
            { let mut o = Mat::default(); move || { imgproc::bilateral_filter(&rgb, &mut o, 5, 30.0, 2.0, core::BORDER_DEFAULT).unwrap(); black_box(&o); } },
        ),
        "ssim" => pair(
            || { black_box(quality::ssim(&s.gray, &s.gray2)); },
            move || { black_box(ssim_cv(&g, &g2).unwrap()); },
        ),
        other => panic!("unknown op {other}"),
    })
}

/// Minimum time in ms of one call over a few batched samples.
fn sample(f: &mut dyn FnMut()) -> f64 {
    f();
    let t = Instant::now();
    f();
    let first = t.elapsed().as_secs_f64() * 1e3;
    let calls = (3.0 / first.max(1e-4)).ceil().clamp(1.0, 5000.0) as usize;
    let started = Instant::now();
    let mut best = f64::MAX;
    let mut n = 0;
    while n < 3 || (n < 9 && started.elapsed().as_secs_f64() < 0.15) {
        let t = Instant::now();
        for _ in 0..calls {
            f();
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e3 / calls as f64);
        n += 1;
    }
    best
}

fn main() -> Res<()> {
    let args: Vec<String> = std::env::args().collect();
    let out_path = args.get(1).cloned().unwrap_or_else(|| "results.csv".into());
    let rounds: usize = args.get(2).and_then(|r| r.parse().ok()).unwrap_or(3);
    let only: Option<Vec<String>> = std::env::var("CIB_OPS").ok().map(|v| v.split(',').map(str::to_owned).collect());
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!("opencv {} | cpus {} | arch {} | os {}", core::CV_VERSION, threads, std::env::consts::ARCH, std::env::consts::OS);
    println!("opencv threads default {} | build: {}", core::get_num_threads()?, core::get_build_information()?.lines().filter(|l| l.contains("CPU/HW") || l.contains("Baseline") || l.contains("Dispatched") || l.contains("Parallel framework")).collect::<Vec<_>>().join(" ; "));
    let pool1 = rayon::ThreadPoolBuilder::new().num_threads(1).build().expect("pool");
    let sizes = [(451u32, 300u32), (640, 480), (1920, 1080)];
    let mut csv = std::fs::File::create(&out_path).expect("csv");
    writeln!(csv, "op,size,mode,oxipix_ms,opencv_ms,r").unwrap();
    for &(w, h) in &sizes {
        let sc = scene(w, h);
        for &name in OPS {
            if only.as_ref().is_some_and(|o| !o.iter().any(|x| x == name)) { continue; }
            let mut pr = build(name, &sc)?;
            for (mode, n) in [("1T", 1usize), ("all", threads)] {
                core::set_num_threads(n as i32)?;
                let (mut best_o, mut best_c) = (f64::MAX, f64::MAX);
                for _ in 0..rounds {
                    let o = if n == 1 { pool1.install(|| sample(&mut pr.oxi)) } else { sample(&mut pr.oxi) };
                    let c = sample(&mut pr.cv);
                    best_o = best_o.min(o);
                    best_c = best_c.min(c);
                }
                let r = best_o / best_c;
                writeln!(csv, "{name},{w}x{h},{mode},{best_o:.4},{best_c:.4},{r:.3}").unwrap();
                println!("{name:18} {w}x{h:<5} {mode:3} oxipix {best_o:9.3} ms  opencv {best_c:9.3} ms  r {r:.2}{}", if r > 1.05 { "  <-- above 1.05" } else { "" });
            }
        }
    }
    Ok(())
}
