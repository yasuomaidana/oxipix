//! The resident Sobel derivatives against their CPU twins, on every byte. Skipped when there is no GPU adapter.

use image::{GrayImage, Luma};
use oxipix_gpu::{GaussianBlur, GpuChannels, GpuContext, GpuOp, Sobel, Threshold};
use oxipix_imgproc::gradient::{Response, normalize_abs, scale_abs, sobel_x, sobel_y};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    GpuContext::new()
        .map_err(|error| eprintln!("skipped: {error}"))
        .ok()
}

/// Uneven content, a gentle picture whose strongest response is small, a checkerboard and black and white
/// halves along each axis (the strongest response, 1020), and a flat picture, whose response is all zero.
fn pictures(width: u32, height: u32) -> [GrayImage; 6] {
    let of = |f: fn(u32, u32) -> u32| {
        GrayImage::from_fn(width, height, |x, y| Luma([f(x, y).to_le_bytes()[0]]))
    };
    [
        of(|x, y| (x * y) ^ (x * 89 + y * 151)),
        of(|x, y| (x * x + y) % 7),
        of(|x, y| (x + y) % 2 * 255),
        of(|x, _| u32::from(x % 6 > 2) * 255),
        of(|_, y| u32::from(y % 6 > 2) * 255),
        of(|_, _| 9),
    ]
}

type Derivative = fn(&GrayImage) -> Response;
type View = fn(&Response) -> GrayImage;

#[rstest]
#[case::x(Sobel::x(), sobel_x, scale_abs)]
#[case::y(Sobel::y(), sobel_y, scale_abs)]
#[case::x_normalized(Sobel::x().normalized(), sobel_x, normalize_abs)]
#[case::y_normalized(Sobel::y().normalized(), sobel_y, normalize_abs)]
fn derivatives_equal_the_cpu(
    context: Option<GpuContext>,
    #[case] op: Sobel,
    #[case] derivative: Derivative,
    #[case] view: View,
    #[values(
        (1, 1), (1, 9), (9, 1), (2, 3), (4, 4), (5, 5), (3, 40), (64, 16), (67, 45), (131, 3), (257, 129)
    )]
    size: (u32, u32),
) {
    let Some(ctx) = context else { return };
    let (width, height) = size;
    pictures(width, height).iter().for_each(|grey| {
        let expected = view(&derivative(grey)).into_raw();
        crate::assert_derivative(&ctx, (ctx.chain().then(op), &op), grey, &expected);
    });
}

/// Blur, two derivatives and a threshold in one submission: each reads the unspecified padding of the one
/// before, and every run starts the measurement anew.
#[rstest]
fn derivatives_chain_without_a_readback(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let ops: [&dyn GpuOp; 4] = [
        &GaussianBlur::new(1.0),
        &Sobel::x().normalized(),
        &Sobel::y(),
        &Threshold::binary(40),
    ];
    let chain = ctx
        .chain()
        .then(GaussianBlur::new(1.0))
        .then(Sobel::x().normalized())
        .then(Sobel::y())
        .then(Threshold::binary(40));
    for picture in pictures(65, 33) {
        let want = ops.iter().fold(picture.as_raw().clone(), |pixels, op| {
            op.run_cpu(&pixels, 65, 33, GpuChannels::Gray).unwrap()
        });
        crate::assert_resident(&ctx, &chain, &picture, &want);
    }
}

#[rstest]
fn colour_pictures_are_rejected(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    crate::assert_rejects_colour(&ctx, &ctx.chain().then(Sobel::x()));
}
