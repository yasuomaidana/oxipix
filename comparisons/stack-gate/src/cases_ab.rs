//! Replaces `cases.rs` when the harness is built against an older tree: only the before/after kernels, which use
//! APIs that every compared tree has.

use crate::inputs::Inputs;
use image::{ImageBuffer, Pixel};
use oxipix_imgproc::{contours, equalize, threshold};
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

pub fn build(i: &Inputs, kernel: &str) -> Op {
    match kernel {
        "contours_dense" => {
            let m = i.gray("dense");
            op(move || contours::find_contours(&m, contours::Retrieval::Tree), |c| count(c.len()))
        }
        "approx_poly_dense" => {
            let found = contours::find_contours(&i.gray("dense"), contours::Retrieval::External);
            op(
                move || found.iter().map(|c| contours::approx_poly_dp(&c.points, 2.0, true).len()).sum::<usize>(),
                |&n| count(n),
            )
        }
        "equalize_hist" => {
            let s = i.gray("gray");
            img(move || equalize::equalize_hist(&s))
        }
        "otsu" => {
            let s = i.gray("coins");
            img(move || threshold::threshold_binary(&s, threshold::otsu_level(&s)))
        }
        other => panic!("unknown kernel {other}"),
    }
}
