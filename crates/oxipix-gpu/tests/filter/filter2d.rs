//! The resident `filter2d` against its CPU twin, on every byte. Skipped when there is no GPU adapter.

use image::{GrayImage, Luma, Rgba, RgbaImage};
use oxipix_gpu::{Filter2d, GpuChannels, GpuContext, GpuOp};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    GpuContext::new()
        .map_err(|error| eprintln!("skipped: {error}"))
        .ok()
}

/// Uneven content: a diagonal ramp mixed with the bits of a product.
fn grey(width: u32, height: u32) -> GrayImage {
    GrayImage::from_fn(width, height, |x, y| {
        Luma([((x * 7 + y * 13) ^ (x * y)).to_le_bytes()[0]])
    })
}

fn rgba(width: u32, height: u32) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        let [v] = grey(width, height).get_pixel(x, y).0;
        Rgba([v, !v, v / 3, v ^ (x as u8)])
    })
}

fn binomial() -> Vec<f32> {
    let row = [1.0f32, 4.0, 6.0, 4.0, 1.0];
    (0..25).map(|j| row[j / 5] * row[j % 5] / 257.0).collect()
}

/// A kernel of rank two, summed without a separable split.
fn plus() -> Vec<f32> {
    let mut kernel = vec![0.0f32; 25];
    for j in [2, 7, 10, 11, 12, 13, 14, 17, 22] {
        kernel[j] = 1.0 / 9.0;
    }
    kernel
}

const SHARPEN: [f32; 9] = [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0];

/// Negative weights: of rank two, of rank one, and with a unit that needs a multiply.
#[rstest]
fn signed_filters_equal_the_cpu_function(
    context: Option<GpuContext>,
    #[values(
        SHARPEN,
        [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0],
        SHARPEN.map(|w| w / 3.0)
    )]
    kernel: [f32; 9],
    #[values((1, 9), (67, 45))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let (op, picture) = (Filter2d::new(&kernel, 3).unwrap(), rgba(size.0, size.1));
    let out = ctx.chain().then(op).run(&ctx.upload(&picture).unwrap());
    let cpu = oxipix_imgproc::filter2d::filter2d(&picture, &kernel, 3);
    assert_eq!(
        out.unwrap().download::<Rgba<u8>>().unwrap().into_raw(),
        cpu.into_raw()
    );
}

#[rstest]
fn grey_filters_equal_the_twin(
    context: Option<GpuContext>,
    #[values(3, 5, 7)] side: usize,
    #[values((1, 1), (3, 40), (64, 16), (67, 45), (131, 3))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let kernel = vec![1.0 / (side * side) as f32; side * side];
    let (op, picture) = (Filter2d::new(&kernel, side).unwrap(), grey(size.0, size.1));
    let out = ctx
        .chain()
        .then(op.clone())
        .run(&ctx.upload(&picture).unwrap());
    let want = op.run_cpu(picture.as_raw(), size.0, size.1, GpuChannels::Gray);
    assert_eq!(
        out.unwrap().download::<Luma<u8>>().unwrap().into_raw(),
        want.unwrap()
    );
}

#[rstest]
fn colour_filters_equal_the_twin(
    context: Option<GpuContext>,
    #[values(binomial(), plus())] kernel: Vec<f32>,
    #[values((1, 9), (16, 16), (67, 45))] size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let (op, picture) = (Filter2d::new(&kernel, 5).unwrap(), rgba(size.0, size.1));
    let out = ctx
        .chain()
        .then(op.clone())
        .run(&ctx.upload(&picture).unwrap());
    let want = op.run_cpu(picture.as_raw(), size.0, size.1, GpuChannels::Rgba);
    assert_eq!(
        out.unwrap().download::<Rgba<u8>>().unwrap().into_raw(),
        want.unwrap()
    );
}

#[rstest]
fn the_twin_is_the_cpu_function(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let (kernel, picture) = (binomial(), rgba(50, 31));
    let op = Filter2d::new(&kernel, 5).unwrap();
    let out = ctx.chain().then(op).run(&ctx.upload(&picture).unwrap());
    let cpu = oxipix_imgproc::filter2d::filter2d(&picture, &kernel, 5);
    assert_eq!(
        out.unwrap().download::<Rgba<u8>>().unwrap().into_raw(),
        cpu.into_raw()
    );
}

/// Two filters in one submission, the second reading the unspecified padding of the first.
#[rstest]
fn filters_chain_without_a_readback(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let (first, second) = (
        Filter2d::new(&[1.0 / 9.0; 9], 3).unwrap(),
        Filter2d::new(&binomial(), 5).unwrap(),
    );
    let picture = grey(65, 33);
    let out = ctx
        .chain()
        .then(first.clone())
        .then(second.clone())
        .run(&ctx.upload(&picture).unwrap());
    let once = first.run_cpu(picture.as_raw(), 65, 33, GpuChannels::Gray);
    let twice = second.run_cpu(&once.unwrap(), 65, 33, GpuChannels::Gray);
    assert_eq!(
        out.unwrap().download::<Luma<u8>>().unwrap().into_raw(),
        twice.unwrap()
    );
}

#[test]
fn kernels_without_an_integer_form_are_refused() {
    assert!(Filter2d::new(&[0.0, -0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0], 3).is_none());
    assert!(Filter2d::new(&[0.1; 9], 4).is_none());
    assert!(Filter2d::new(&[0.1; 8], 3).is_none());
    assert!(Filter2d::new(&[0.5, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0], 3).is_none());
}
