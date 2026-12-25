//! The `oxipix` side of every probe. Kernel names and parameters match `cpp/`.
//!
//! Every family is one function behind its own cargo feature, with its imports inside it, so that a ref which
//! lacks one API still builds all the others.

mod analysis;
mod filters;
mod geometry;
mod pixels;

use crate::inputs::Inputs;
use image::{ImageBuffer, Pixel};
use std::hint::black_box;

pub type Digest = (f64, f64, f64);
pub type Op = Box<dyn FnMut(bool) -> Option<Digest> + Send>;
/// Builds the op of a kernel of one family, or `None` for a kernel of another family.
type Family = fn(&Inputs, &str) -> Option<Op>;

pub fn build(i: &Inputs, kernel: &str) -> Option<Op> {
    [
        analysis::FAMILIES,
        filters::FAMILIES,
        geometry::FAMILIES,
        pixels::FAMILIES,
    ]
    .concat()
    .iter()
    .find_map(|family| family(i, kernel))
}

#[allow(dead_code)]
fn op<T>(
    mut call: impl FnMut() -> T + Send + 'static,
    digest: impl Fn(&T) -> Digest + Send + 'static,
) -> Op {
    Box::new(move |want| {
        let out = black_box(call());
        want.then(|| digest(&out))
    })
}

#[allow(dead_code)]
fn img<P: Pixel<Subpixel = u8> + 'static>(
    call: impl FnMut() -> ImageBuffer<P, Vec<u8>> + Send + 'static,
) -> Op
where
    ImageBuffer<P, Vec<u8>>: Send,
{
    op(call, |o| {
        let raw = o.as_raw();
        let sum: u64 = raw.iter().map(|&v| u64::from(v)).sum();
        (
            f64::from(o.width()),
            f64::from(o.height()),
            sum as f64 / raw.len() as f64,
        )
    })
}

#[allow(dead_code)]
fn count(n: usize) -> Digest {
    (n as f64, 1.0, 0.0)
}

#[allow(dead_code)]
fn floats(w: u32, h: u32, v: &[f32]) -> Digest {
    (
        f64::from(w),
        f64::from(h),
        v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64,
    )
}

/// The inverse rotation by 30 degrees and scale 0.6 about the centre.
#[allow(dead_code)]
fn rotation(w: u32, h: u32) -> [f32; 6] {
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let (s, c) = (-30.0f32.to_radians()).sin_cos();
    let k = 1.0 / 0.6;
    [
        c * k,
        -s * k,
        cx - (c * cx - s * cy) * k,
        s * k,
        c * k,
        cy - (s * cx + c * cy) * k,
    ]
}
