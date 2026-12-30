//! The `oxipix` side of every probe. Kernel names and parameters match `cpp/`.
//!
//! Every family is one function behind its own cargo feature, with its imports inside it, so that a ref which
//! lacks one API still builds all the others.

mod analysis;
mod filters;
mod geometry;
mod mosaic;
mod page;
mod pixels;

use crate::compare::Data;
use crate::found::Found;
use crate::inputs::Inputs;
use image::{ImageBuffer, Pixel};
use std::hint::black_box;

pub type Digest = (f64, f64, f64);
/// What one call returned, in the form `compare` needs.
pub struct Output {
    pub digest: Digest,
    pub data: Data,
}
pub type Op = Box<dyn FnMut(bool) -> Option<Output> + Send>;
/// Builds the op of a kernel of one family, or `None` for a kernel of another family.
type Family = fn(&Inputs, &str) -> Option<Op>;

pub fn build(i: &Inputs, kernel: &str) -> Option<Op> {
    [
        analysis::FAMILIES,
        filters::FAMILIES,
        geometry::FAMILIES,
        mosaic::FAMILIES,
        page::FAMILIES,
        pixels::FAMILIES,
    ]
    .concat()
    .iter()
    .find_map(|family| family(i, kernel))
}

/// The right output where it is known, else what the kernel returns: a check of the limits must not depend on how
/// well two frames were stitched.
pub fn perfect(i: &Inputs, kernel: &str) -> Option<Output> {
    #[cfg(feature = "mosaic")]
    if let Some(known) = mosaic::known(i, kernel) {
        return Some(known);
    }
    build(i, kernel)?(true)
}

#[allow(dead_code)]
fn op<T>(
    mut call: impl FnMut() -> T + Send + 'static,
    output: impl Fn(&T) -> Output + Send + 'static,
) -> Op {
    Box::new(move |want| {
        let out = black_box(call());
        want.then(|| output(&out))
    })
}

#[allow(dead_code)]
fn img<P: Pixel<Subpixel = u8> + 'static>(
    call: impl FnMut() -> ImageBuffer<P, Vec<u8>> + Send + 'static,
) -> Op
where
    ImageBuffer<P, Vec<u8>>: Send,
{
    op(call, picture)
}

/// A kernel that writes into `out`, which is kept from call to call as the OpenCV side keeps its `cv::Mat`. `out`
/// starts full of other bytes; when the output is wanted, which is never a timed call, it must equal `fresh`, the
/// picture the allocating form returns.
#[allow(dead_code)]
fn kept<P: Pixel<Subpixel = u8> + 'static>(
    (w, h): (u32, u32),
    mut call: impl FnMut(&mut ImageBuffer<P, Vec<u8>>) + Send + 'static,
    fresh: impl Fn() -> ImageBuffer<P, Vec<u8>> + Send + 'static,
) -> Op
where
    ImageBuffer<P, Vec<u8>>: Send,
{
    let len = w as usize * h as usize * usize::from(P::CHANNEL_COUNT);
    let mut out = ImageBuffer::from_raw(w, h, vec![0xA5; len]).expect("size");
    Box::new(move |want| {
        call(&mut out);
        black_box(out.as_raw());
        want.then(|| {
            let fresh = fresh();
            assert!(
                out.dimensions() == fresh.dimensions() && out.as_raw() == fresh.as_raw(),
                "the kept picture differs from the one the allocating form returns"
            );
            picture(&out)
        })
    })
}

/// A picture with its mean.
#[allow(dead_code)]
fn picture<P: Pixel<Subpixel = u8>>(o: &ImageBuffer<P, Vec<u8>>) -> Output {
    let raw = o.as_raw();
    let sum: u64 = raw.iter().map(|&v| u64::from(v)).sum();
    Output {
        digest: (
            f64::from(o.width()),
            f64::from(o.height()),
            sum as f64 / raw.len() as f64,
        ),
        data: if P::CHANNEL_COUNT == 4 {
            Data::Rgba(raw.clone())
        } else {
            Data::Bytes(raw.clone())
        },
    }
}

/// A warp whose output pixels read the `w` x `h` input at `source`.
#[allow(dead_code)]
fn warp(
    size: (u32, u32),
    call: impl FnMut() -> image::RgbaImage + Send + 'static,
    source: impl Fn((f64, f64)) -> (f64, f64) + Send + 'static,
) -> Op {
    op(call, move |o| Output {
        digest: picture(o).digest,
        data: Data::Warp(o.as_raw().clone(), crate::edge::band(size, &source)),
    })
}

/// How many things were found.
#[allow(dead_code)]
fn count(n: usize) -> Output {
    Output {
        digest: (n as f64, 1.0, 0.0),
        data: Data::Values(vec![n as f64]),
    }
}

/// Things found, `N` numbers each, in any order.
#[allow(dead_code)]
fn rows<const N: usize>(found: impl Iterator<Item = [f64; N]>) -> Output {
    things(Found::Rows(found.map(Vec::from).collect()))
}

/// Rows, components or contours, with how many there are.
#[allow(dead_code)]
fn things(found: Found) -> Output {
    Output {
        digest: (found.len() as f64, 1.0, 0.0),
        data: Data::Found(found),
    }
}

/// A few measured numbers.
#[allow(dead_code)]
fn values(v: &[f64]) -> Output {
    Output {
        // A height of 0 marks measured numbers for `gate.py`.
        digest: (v.len() as f64, 0.0, v.iter().sum::<f64>() / v.len() as f64),
        data: Data::Values(v.to_vec()),
    }
}

#[allow(dead_code)]
fn floats(w: u32, h: u32, v: &[f32]) -> Output {
    let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / v.len() as f64;
    Output {
        digest: (f64::from(w), f64::from(h), mean),
        data: Data::Floats(v.to_vec()),
    }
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
