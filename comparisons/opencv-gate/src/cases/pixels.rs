//! Per-pixel kernels.

use super::{Family, Op};
#[allow(unused_imports)]
use super::{count, floats, img, op, rotation};
use crate::inputs::Inputs;

pub const FAMILIES: &[Family] = &[
    #[cfg(feature = "arith")]
    arith,
    #[cfg(feature = "equalize")]
    equalize,
    #[cfg(feature = "threshold")]
    otsu,
    #[cfg(feature = "adaptive")]
    adaptive,
    #[cfg(feature = "hsv")]
    hsv,
    #[cfg(feature = "clahe")]
    contrast,
    #[cfg(feature = "sharpen")]
    sharpen,
];

#[cfg(feature = "arith")]
fn arith(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::arith;
    let weights = match kernel {
        "add_weighted_general" => (0.6, 0.4, -3.3),
        "add_weighted_37" => (0.3, 0.7, 0.0),
        "add_weighted_half" => (0.5, 0.5, 0.0),
        "convert_scale" => {
            let s = i.rgb("rgb");
            return Some(img(move || arith::convert_scale(&s, 1.3, 40.0)));
        }
        _ => return None,
    };
    let (a, b) = (i.rgb("rgb"), i.rgb("rgb2"));
    Some(img(move || {
        arith::add_weighted(&a, &b, weights).expect("equal sizes")
    }))
}

#[cfg(feature = "equalize")]
fn equalize(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::equalize;
    (kernel == "equalize_hist").then(|| {
        let s = i.gray("gray");
        img(move || equalize::equalize_hist(&s))
    })
}

#[cfg(feature = "threshold")]
fn otsu(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::threshold;
    (kernel == "otsu").then(|| {
        let s = i.gray("coins");
        img(move || threshold::threshold_binary(&s, threshold::otsu_level(&s)))
    })
}

#[cfg(feature = "adaptive")]
fn adaptive(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::threshold::adaptive_threshold;
    (kernel == "adaptive_threshold").then(|| {
        let s = i.gray("gray");
        img(move || adaptive_threshold(&s, 12, 1.0))
    })
}

#[cfg(feature = "hsv")]
fn hsv(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::threshold::{HsvRange, in_range_hsv};
    let red = |hue_low, hue_high| HsvRange {
        hue_low,
        hue_high,
        saturation: 128,
        value: 102,
    };
    (kernel == "in_range_hsv").then(|| {
        let s = i.rgb("logo");
        img(move || in_range_hsv(&s, &[red(244, 255), red(0, 11)]))
    })
}

#[cfg(feature = "clahe")]
fn contrast(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::clahe;
    (kernel == "clahe").then(|| {
        let s = i.gray("gray");
        img(move || clahe::clahe(&s, 2.0, (8, 8)))
    })
}

#[cfg(feature = "sharpen")]
fn sharpen(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_imgproc::sharpen;
    let s = || i.gray("gray");
    match kernel {
        "unsharp" => {
            let s = s();
            Some(img(move || sharpen::unsharp_mask(&s, 1.5, 1.0, 0)))
        }
        "laplaciansharpen" => {
            let s = s();
            Some(img(move || sharpen::laplacian_sharpen(&s, 1.0)))
        }
        _ => None,
    }
}
