//! The resident line transform against `oxipix_imgproc::hough::hough_lines`: the same lines, bit for bit, in the
//! same order. Skipped when there is no GPU adapter.

use image::{GrayImage, Luma};
use oxipix_gpu::{Canny, GaussianBlur, GpuChannels, GpuContext, GpuError, hough_lines};
use oxipix_imgproc::{canny, hough};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

/// About one pixel in `sparsity` set, from a linear congruential sequence, with a diagonal through them.
fn speckled(width: u32, height: u32, sparsity: u32) -> GrayImage {
    let mut state = 1u32;
    let mut picture = GrayImage::new(width, height);
    for (x, y, pixel) in picture.enumerate_pixels_mut() {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        if (state >> 8).is_multiple_of(sparsity) || x == y {
            pixel.0[0] = 1 + (state >> 24).min(254) as u8;
        }
    }
    picture
}

fn bits(lines: &[(f32, f32)]) -> Vec<(u32, u32)> {
    lines
        .iter()
        .map(|(rho, theta)| (rho.to_bits(), theta.to_bits()))
        .collect()
}

#[rstest]
#[case::one_pixel(1, 1, 1, 0)]
#[case::one_row(70, 1, 2, 3)]
#[case::one_column(1, 70, 2, 3)]
#[case::padded_rows(13, 40, 3, 2)]
#[case::full(33, 17, 1, 0)]
#[case::many_lines(301, 200, 7, 4)]
#[case::large(640, 480, 11, 60)]
#[case::votes_next_to_a_half(1240, 1754, 40, 60)]
#[case::none_pass(64, 64, 5, 100_000)]
fn resident_lines_equal_the_cpu(
    context: Option<GpuContext>,
    #[case] width: u32,
    #[case] height: u32,
    #[case] sparsity: u32,
    #[case] threshold: u32,
) {
    let Some(ctx) = context else { return };
    let edges = speckled(width, height, sparsity);
    let resident = ctx.upload(&edges).unwrap();
    let want = hough::hough_lines(&edges, threshold);
    // Twice: the second run takes its buffers, with the first run's votes in them, from the pool.
    for _ in 0..2 {
        let got = hough_lines(&ctx, &resident, threshold).unwrap();
        assert_eq!(bits(&got), bits(&want));
    }
}

#[rstest]
fn a_chain_of_blur_and_canny_ends_in_the_cpu_lines(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    // Stripes and a box: long straight edges.
    let picture = GrayImage::from_fn(320, 240, |x, y| {
        let boxed = (60..250).contains(&x) && (40..190).contains(&y);
        Luma([if boxed {
            220
        } else if (x + y) % 97 < 40 {
            110
        } else {
            20
        }])
    });
    let chain = ctx.chain().then(GaussianBlur::new(1.4)).then(Canny {
        low: 50.0,
        high: 150.0,
    });
    let edges = chain.run(&ctx.upload(&picture).unwrap()).unwrap();
    let got = hough_lines(&ctx, &edges, 80).unwrap();
    let want = hough::hough_lines(&canny::canny(&picture, 50.0, 150.0), 80);
    assert!(!want.is_empty());
    assert_eq!(bits(&got), bits(&want));
}

#[rstest]
fn empty_pictures_have_no_lines_and_other_pictures_are_refused(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let empty = ctx.create_image(0, 7, GpuChannels::Gray).unwrap();
    assert!(hough_lines(&ctx, &empty, 1).unwrap().is_empty());
    let colour = ctx.create_image(4, 4, GpuChannels::Rgba).unwrap();
    assert!(matches!(
        hough_lines(&ctx, &colour, 1),
        Err(GpuError::UnsupportedChannels(GpuChannels::Rgba))
    ));
    let other = pollster::block_on(GpuContext::new_async()).unwrap();
    let foreign = other.create_image(4, 4, GpuChannels::Gray).unwrap();
    assert!(matches!(
        hough_lines(&ctx, &foreign, 1),
        Err(GpuError::ForeignImage)
    ));
}
