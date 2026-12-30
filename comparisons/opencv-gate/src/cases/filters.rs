//! Neighbourhood filters and the measures built on them.

use super::{Family, Op};
#[allow(unused_imports)]
use super::{count, floats, img, kept, op, rotation, values};
use crate::inputs::Inputs;

pub const FAMILIES: &[Family] = &[
    #[cfg(feature = "blur")]
    gaussian,
    #[cfg(feature = "blurinto")]
    gaussian_into,
    #[cfg(feature = "canny")]
    canny,
    #[cfg(feature = "sobel")]
    sobel,
    #[cfg(feature = "filter2d")]
    filter2d,
    #[cfg(feature = "bilateral")]
    bilateral,
    #[cfg(feature = "median")]
    median,
    #[cfg(feature = "morph")]
    morph,
    #[cfg(feature = "ssim")]
    ssim,
];

#[cfg(feature = "blur")]
fn gaussian(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::blur;
    match kernel {
        "gaussian14_gray" => {
            let s = i.gray("gray");
            Some(img(move || blur::gaussian_blur(&s, 1.4)))
        }
        "gaussian10_rgb" => {
            let s = i.rgb("rgb");
            Some(img(move || blur::gaussian_blur(&s, 1.0)))
        }
        "gaussian11r2_rgb" => {
            let s = i.rgb("rgb");
            Some(img(move || blur::gaussian_blur_radius(&s, 1.1, 2)))
        }
        "gaussian25_rgb" => {
            let s = i.rgb("rgb");
            Some(img(move || blur::gaussian_blur(&s, 2.5)))
        }
        _ => None,
    }
}

/// The Gaussian cells with the output kept between calls, and one window of 11 taps, which is wider than the
/// 9 that are blurred straight into the caller's picture.
#[cfg(feature = "blurinto")]
fn gaussian_into(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::blur;
    let size = (i.w, i.h);
    match kernel {
        "gaussian14_gray_into" => {
            let (s, same) = (i.gray("gray"), i.gray("gray"));
            Some(kept(
                size,
                move |out| blur::gaussian_blur_into(&s, 1.4, out),
                move || blur::gaussian_blur(&same, 1.4),
            ))
        }
        "gaussian11r2_rgb_into" => {
            let (s, same) = (i.rgb("rgb"), i.rgb("rgb"));
            Some(kept(
                size,
                move |out| blur::gaussian_blur_radius_into(&s, 1.1, 2, out),
                move || blur::gaussian_blur_radius(&same, 1.1, 2),
            ))
        }
        "gaussian10_rgb_into" | "gaussian25_rgb_into" => {
            let sigma = if kernel == "gaussian10_rgb_into" {
                1.0
            } else {
                2.5
            };
            let (s, same) = (i.rgb("rgb"), i.rgb("rgb"));
            Some(kept(
                size,
                move |out| blur::gaussian_blur_into(&s, sigma, out),
                move || blur::gaussian_blur(&same, sigma),
            ))
        }
        _ => None,
    }
}

#[cfg(feature = "canny")]
fn canny(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::canny;
    (kernel == "canny").then(|| {
        let s = i.gray("gray");
        img(move || canny::canny(&s, 50.0, 150.0))
    })
}

#[cfg(feature = "sobel")]
fn sobel(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::gradient;
    (kernel == "sobel_x").then(|| {
        let s = i.gray("gray");
        img(move || gradient::scale_abs(&gradient::sobel_x(&s)))
    })
}

#[cfg(feature = "filter2d")]
fn filter2d(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::filter2d::filter2d;
    match kernel {
        "filter2d_box_rgb" => {
            let s = i.rgb("rgb");
            Some(img(move || filter2d(&s, &[1.0 / 25.0; 25], 5)))
        }
        "filter2d_box_gray" => {
            let s = i.gray("gray");
            Some(img(move || filter2d(&s, &[1.0 / 25.0; 25], 5)))
        }
        "filter2d_sharpen_rgb" => {
            let s = i.rgb("rgb");
            Some(img(move || {
                filter2d(&s, &[0., -1., 0., -1., 5., -1., 0., -1., 0.], 3)
            }))
        }
        _ => None,
    }
}

#[cfg(feature = "bilateral")]
fn bilateral(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::bilateral::bilateral_filter;
    match kernel {
        "bilateral_rgb" => {
            let s = i.rgb("rgb");
            Some(img(move || bilateral_filter(&s, 2, 30.0, 2.0)))
        }
        "bilateral_gray" => {
            let s = i.gray("gray");
            Some(img(move || bilateral_filter(&s, 2, 30.0, 2.0)))
        }
        _ => None,
    }
}

#[cfg(feature = "median")]
fn median(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::median;
    let radius = match kernel {
        "median3_rgb" => 1,
        "median5_rgb" => 2,
        _ => return None,
    };
    let s = i.rgb("rgb");
    Some(img(move || median::median_blur(&s, radius)))
}

#[cfg(feature = "morph")]
fn morph(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::morph;
    // `morph_<op>_<radius>`.
    let (name, radius) = kernel.strip_prefix("morph_")?.split_once('_')?;
    let f = [
        (
            "erode",
            morph::erode as fn(&image::GrayImage, u32, u32) -> image::GrayImage,
        ),
        ("dilate", morph::dilate),
        ("open", morph::open),
        ("close", morph::close),
        ("tophat", morph::top_hat),
        ("blackhat", morph::black_hat),
        ("gradient", morph::gradient),
    ]
    .into_iter()
    .find(|(n, _)| *n == name)?
    .1;
    let (s, r) = (i.gray("gray"), radius.parse().ok()?);
    Some(img(move || f(&s, r, r)))
}

#[cfg(feature = "ssim")]
fn ssim(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::quality;
    (kernel == "ssim").then(|| {
        let (a, b) = (i.gray("gray"), i.gray("gray2"));
        op(
            move || quality::ssim(&a, &b).expect("equal sizes"),
            |&v| values(&[v]),
        )
    })
}
