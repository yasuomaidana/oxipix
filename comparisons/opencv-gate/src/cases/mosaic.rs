//! Page cropping, unwarping, registration, stitching and vectorising.

use super::{Family, Op};
#[allow(unused_imports)]
use super::{Output, img, op, picture, values, warp};
#[allow(unused_imports)]
use crate::compare::Data;
use crate::inputs::Inputs;
#[allow(unused_imports)]
use crate::placement::Canvas;
#[allow(unused_imports)]
use image::RgbaImage;

pub const FAMILIES: &[Family] = &[
    #[cfg(feature = "mosaic")]
    unwarp,
    #[cfg(feature = "mosaic")]
    planes,
    #[cfg(feature = "mosaic")]
    register,
    #[cfg(feature = "mosaic")]
    stitch,
    #[cfg(feature = "vectorize")]
    vectorize,
];

#[cfg(feature = "mosaic")]
fn unwarp(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_mosaic::{auto_dewarp_dominant_quad, unwarp_quad_rgba};
    let (w, h) = (i.w, i.h);
    match kernel {
        "page_crop" => {
            let s = i.rgba("page_rgba");
            let (cw, ch) = (w * 4 / 5, h * 4 / 5);
            let (x0, y0) = (f64::from(w / 10), f64::from(h / 10));
            let (x1, y1) = (x0 + f64::from(cw - 1), y0 + f64::from(ch - 1));
            let quad = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
            Some(img(move || {
                unwarp_quad_rgba(&s, &quad, cw, ch).expect("a crop")
            }))
        }
        "page_unwarp" => {
            let s = i.rgba("page_rgba");
            let (x, y) = (f64::from(w - 1), f64::from(h - 1));
            let quad = [
                (0.05 * x, 0.02 * y),
                (0.97 * x, 0.0),
                (x, 0.98 * y),
                (0.0, y),
            ];
            Some(warp(
                (w, h),
                move || unwarp_quad_rgba(&s, &quad, w, h).expect("a quadrilateral"),
                crate::edge::onto(quad, (x, y)),
            ))
        }
        "page_dewarp" => {
            let s = i.rgba("desk_rgba");
            Some(img(move || {
                let mut page = s.clone();
                auto_dewarp_dominant_quad(&mut page, 0.2).expect("a page");
                page
            }))
        }
        _ => None,
    }
}

/// The cost of taking the colour planes apart and putting them back, around a filter that only copies.
#[cfg(feature = "mosaic")]
fn planes(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_mosaic::map_rgb_channels;
    if kernel != "page_planes" {
        return None;
    }
    let mut s = i.rgba("page_rgba");
    Some(Box::new(move |want| {
        map_rgb_channels(&mut s, |_, plane, _, _| plane.to_vec());
        std::hint::black_box(&s);
        want.then(|| picture(&s))
    }))
}

/// Two photos of one page, `(left, top, width, height)` each.
#[cfg(feature = "mosaic")]
fn pair(s: RgbaImage, first: [u32; 4], second: [u32; 4]) -> (RgbaImage, RgbaImage) {
    let cut = |[x, y, w, h]: [u32; 4]| image::imageops::crop_imm(&s, x, y, w, h).to_image();
    (cut(first), cut(second))
}

/// The picture `name` as an upper and a lower part of 3/5 of its height that share 1/5 of it, the lower one shifted by
/// `shift` columns.
#[cfg(feature = "mosaic")]
fn halves(i: &Inputs, name: &str, shift: u32) -> (RgbaImage, RgbaImage, u32) {
    let (w, part, step) = (i.w - shift, i.h * 3 / 5, i.h * 2 / 5);
    let (a, b) = pair(i.rgba(name), [0, 0, w, part], [shift, step, w, part]);
    (a, b, part - step)
}

/// The upper and the lower half of a page, which do not overlap. The first five text lines of the lower half are
/// replaced by five of the last eight of the upper one, as when an invoice repeats some goods: put on top of each
/// other there, the three lines below still differ.
#[cfg(feature = "mosaic")]
fn apart(i: &Inputs) -> (RgbaImage, RgbaImage) {
    let (half, lines) = (i.h / 2, |n: u32| i.h * n / 64);
    let page = i.rgba("page_rgba");
    let (a, mut b) = pair(page, [0, 0, i.w, half], [0, half, i.w, half]);
    let goods = image::imageops::crop_imm(&a, 0, half - lines(8), i.w, lines(5)).to_image();
    image::imageops::replace(&mut b, &goods, 0, 0);
    (a, b)
}

#[cfg(feature = "mosaic")]
fn register(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_mosaic::{
        OverlapAxis, detect_strip_overlap_zmad, estimate_orthogonal_drift_ecc, find_strip_overlap,
    };
    match kernel {
        "page_overlap" => {
            let (a, b, _) = halves(i, "page_rgba", 0);
            Some(op(
                move || detect_strip_overlap_zmad(&a, &b, OverlapAxis::Vertical, 0.05, 0.6),
                |&(overlap, _)| values(&[f64::from(overlap)]),
            ))
        }
        "page_overlap_proof" => {
            let (a, b, _) = halves(i, "page_rgba", 3);
            Some(op(
                move || find_strip_overlap(&a, &b, OverlapAxis::Vertical, 0.05, 0.6).expect("one"),
                |found| values(&[f64::from(found.overlap), found.drift as f64]),
            ))
        }
        "page_drift" => {
            let (a, b, overlap) = halves(i, "page_rgba", 3);
            Some(op(
                move || estimate_orthogonal_drift_ecc(&a, &b, OverlapAxis::Vertical, overlap),
                |&drift| values(&[drift as f64]),
            ))
        }
        _ => None,
    }
}

/// The known picture of a panorama cell, and the two frames cut from it.
#[cfg(feature = "mosaic")]
fn frames(i: &Inputs, kernel: &str) -> (RgbaImage, RgbaImage, RgbaImage) {
    let text = kernel == "page_panorama";
    let source = i.rgba(if text { "page_rgba" } else { "scene_rgba" });
    let (part, step) = (i.h * 3 / 5, i.h * 2 / 5);
    let whole = [0, 0, i.w, step + part];
    let truth = pair(source.clone(), whole, whole).0;
    let (a, b) = pair(source, [0, 0, i.w, part], [0, step, i.w, part]);
    (truth, a, b)
}

/// A panorama beside the known picture.
#[cfg(feature = "mosaic")]
fn stitched(o: &RgbaImage, truth: &RgbaImage) -> Output {
    let ours = Canvas::new(o.clone());
    Output {
        digest: values(&ours.numbers()).digest,
        data: Data::Panorama {
            ours,
            truth: Canvas::new(truth.clone()),
        },
    }
}

#[cfg(feature = "mosaic")]
fn refusal(apart: bool, overlapping: bool) -> Output {
    Output {
        digest: values(&[f64::from(apart)]).digest,
        data: Data::Stitched { apart, overlapping },
    }
}

/// The right output of the cells that have one.
#[cfg(feature = "mosaic")]
pub fn known(i: &Inputs, kernel: &str) -> Option<Output> {
    match kernel {
        "page_panorama" | "page_panorama_scene" => {
            let truth = frames(i, kernel).0;
            Some(stitched(&truth, &truth))
        }
        "page_panorama_apart" => Some(refusal(false, true)),
        _ => None,
    }
}

#[cfg(feature = "mosaic")]
fn stitch(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_mosaic::{
        stitch_frames_feathered, stitch_pair_horizontal, stitch_pair_vertical, stitch_panorama,
    };
    match kernel {
        "page_stitch_down" => {
            let (a, b, overlap) = halves(i, "page_rgba", 0);
            Some(img(move || {
                stitch_pair_vertical(&a, &b, overlap).expect("a pair")
            }))
        }
        "page_stitch_across" => {
            let (part, step) = (i.w * 3 / 5, i.w * 2 / 5);
            let page = i.rgba("page_rgba");
            let (a, b) = pair(page, [0, 0, part, i.h], [step, 0, part, i.h]);
            Some(img(move || {
                stitch_pair_horizontal(&a, &b, part - step).expect("a pair")
            }))
        }
        "page_stitch_frames" => {
            let (a, b, overlap) = halves(i, "page_rgba", 0);
            let below = i64::from(a.height() - overlap);
            Some(img(move || {
                stitch_frames_feathered(&[(&a, 0, 0), (&b, 0, below)], 24).expect("two frames")
            }))
        }
        "page_panorama_apart" => {
            let (a, b) = apart(i);
            let (_, upper, lower) = frames(i, "page_panorama");
            Some(op(
                move || stitch_panorama(&[&a, &b]).is_ok(),
                move |&done| refusal(done, stitch_panorama(&[&upper, &lower]).is_ok()),
            ))
        }
        "page_panorama" | "page_panorama_scene" => {
            let (truth, a, b) = frames(i, kernel);
            Some(op(
                move || stitch_panorama(&[&a, &b]).expect("overlapping frames"),
                move |o| stitched(o, &truth),
            ))
        }
        _ => None,
    }
}

#[cfg(feature = "vectorize")]
fn vectorize(i: &Inputs, kernel: &str) -> Option<Op> {
    use oxipix_vectorize::{VectorizeConfig, otsu_threshold, vectorize_rgba_to_svg};
    match kernel {
        "page_otsu_vectorize" => {
            let s = i.gray("page");
            Some(op(move || otsu_threshold(&s), |&v| values(&[f64::from(v)])))
        }
        "page_vectorize" => {
            let s = i.rgba("page_rgba");
            Some(op(
                move || {
                    let config = VectorizeConfig {
                        grid_step: 4.0,
                        rdp_epsilon: 1.5,
                    };
                    vectorize_rgba_to_svg(&s, config)
                },
                |g| {
                    let points: usize = g.paths.iter().map(|p| p.points.len()).sum();
                    values(&[g.paths.len() as f64, points as f64])
                },
            ))
        }
        _ => None,
    }
}
