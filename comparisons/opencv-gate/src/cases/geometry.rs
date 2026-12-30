//! Warps, resizes and pyramids.

use super::{Family, Op};
#[allow(unused_imports)]
use super::{count, floats, img, kept, op, rotation};
use crate::inputs::Inputs;

pub const FAMILIES: &[Family] = &[
    #[cfg(feature = "warp")]
    warps,
    #[cfg(all(feature = "warp", feature = "blur"))]
    warp_blur,
    // Not `warp` as well: `run.sh` tries each family alone, and this one must fail there against a ref without
    // the function.
    #[cfg(feature = "blurinto")]
    warp_blur_into,
    #[cfg(feature = "undistort")]
    undistort,
    #[cfg(feature = "resize")]
    resized,
    #[cfg(feature = "area")]
    area,
    #[cfg(feature = "pyrdown")]
    pyrdown,
    #[cfg(feature = "pyrup")]
    pyrup,
];

#[cfg(feature = "warp")]
fn warps(i: &Inputs, kernel: &str) -> Option<Op> {
    use image::RgbaImage;
    use oxipix_imgproc::warp;
    let (w, h) = (i.w, i.h);
    let rgba = || RgbaImage::from_raw(w, h, i.raw("rgba")).expect("size");
    let m = rotation(w, h);
    match kernel {
        "warp_affine" => {
            let s = rgba();
            Some(img(move || warp::warp_affine(&s, &m, (w, h))))
        }
        "warp_perspective" => {
            let (mx, my) = (w as f32 - 1.0, h as f32 - 1.0);
            let page = [(0.0, 0.0), (mx, 0.0), (mx, my), (0.0, my)];
            let quad = [
                (0.05 * mx, 0.02 * my),
                (0.97 * mx, 0.0),
                (mx, 0.98 * my),
                (0.0, my),
            ];
            let (s, p) = (rgba(), warp::homography(&page, &quad).expect("homography"));
            Some(img(move || warp::warp_perspective(&s, &p, (w, h))))
        }
        "remap" => {
            let s = rgba();
            let map: Vec<(f32, f32)> = (0..h)
                .flat_map(|y| (0..w).map(move |x| (x as f32, y as f32)))
                .map(|(x, y)| (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]))
                .collect();
            Some(img(move || warp::remap(&s, &map, (w, h))))
        }
        _ => None,
    }
}

#[cfg(all(feature = "warp", feature = "blur"))]
fn warp_blur(i: &Inputs, kernel: &str) -> Option<Op> {
    use image::RgbaImage;
    use oxipix_imgproc::{blur, warp};
    (kernel == "warp_blur").then(|| {
        let (w, h) = (i.w, i.h);
        let (s, m) = (
            RgbaImage::from_raw(w, h, i.raw("rgba")).expect("size"),
            rotation(w, h),
        );
        img(move || blur::gaussian_blur(&warp::warp_affine(&s, &m, (w, h)), 1.4))
    })
}

/// `warp_blur` with both pictures kept between calls, as on the OpenCV side of this cell.
#[cfg(feature = "blurinto")]
fn warp_blur_into(i: &Inputs, kernel: &str) -> Option<Op> {
    use image::RgbaImage;
    use oxipix_imgproc::{blur, warp};
    (kernel == "warp_blur_into").then(|| {
        let (w, h) = (i.w, i.h);
        let rgba = || RgbaImage::from_raw(w, h, i.raw("rgba")).expect("size");
        let (s, same, m) = (rgba(), rgba(), rotation(w, h));
        let mut warped = RgbaImage::new(w, h);
        kept(
            (w, h),
            move |out| {
                warp::warp_affine_into(&s, &m, &mut warped);
                blur::gaussian_blur_into(&warped, 1.4, out);
            },
            move || blur::gaussian_blur(&warp::warp_affine(&same, &m, (w, h)), 1.4),
        )
    })
}

#[cfg(feature = "undistort")]
fn undistort(i: &Inputs, kernel: &str) -> Option<Op> {
    use image::RgbaImage;
    use oxipix_imgproc::undistort::{Distortion, Intrinsics, undistort};
    (kernel == "undistort").then(|| {
        let (w, h) = (i.w as f32, i.h as f32);
        let s = RgbaImage::from_raw(i.w, i.h, i.raw("rgba")).expect("size");
        let k = Intrinsics {
            fx: w,
            fy: w,
            cx: w / 2.0,
            cy: h / 2.0,
        };
        img(move || undistort(&s, &k, &Distortion::barrel(0.15)))
    })
}

#[cfg(feature = "resize")]
fn resized(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};
    // `resize_<kleidi|exact>_<num>_<den>_c<1|3>`.
    let parts: Vec<&str> = kernel.strip_prefix("resize_")?.split('_').collect();
    let (n, d): (u32, u32) = (parts[1].parse().ok()?, parts[2].parse().ok()?);
    let (w, h) = (i.w * n / d, i.h * n / d);
    // OpenCV on x86_64 has no KleidiCV: its generic code is the `Portable` mode.
    let compat = match parts[0] {
        "exact" => ResizeCompat::Exact,
        _ if cfg!(target_arch = "x86_64") => ResizeCompat::Portable,
        _ => ResizeCompat::KleidiCv,
    };
    Some(if parts[3] == "c1" {
        let s = i.gray("gray");
        img(move || resize(&s, w, h, compat))
    } else {
        let s = i.rgb("rgb");
        img(move || resize(&s, w, h, compat))
    })
}

#[cfg(feature = "area")]
fn area(i: &Inputs, kernel: &str) -> Option<Op> {
    use image::RgbaImage;
    use oxipix_imgproc::geometry::resize::resize_area;
    // `area_<num>_<den>_c<1|4>`.
    let parts: Vec<&str> = kernel.strip_prefix("area_")?.split('_').collect();
    let (n, d): (u32, u32) = (parts[0].parse().ok()?, parts[1].parse().ok()?);
    let (w, h) = (i.w * n / d, i.h * n / d);
    Some(if parts[2] == "c1" {
        let s = i.gray("gray");
        img(move || resize_area(&s, w, h))
    } else {
        let s = RgbaImage::from_raw(i.w, i.h, i.raw("rgba")).expect("size");
        img(move || resize_area(&s, w, h))
    })
}

#[cfg(feature = "pyrdown")]
fn pyrdown(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::pyramid::pyr_down;
    match kernel {
        "pyrdown_c1" => {
            let s = i.gray("gray");
            Some(img(move || pyr_down(&s)))
        }
        "pyrdown_c3" => {
            let s = i.rgb("rgb");
            Some(img(move || pyr_down(&s)))
        }
        _ => None,
    }
}

#[cfg(feature = "pyrup")]
fn pyrup(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::pyramid::pyr_up;
    (kernel == "pyrup_c3").then(|| {
        let s = i.rgb("rgb");
        img(move || pyr_up(&s))
    })
}
