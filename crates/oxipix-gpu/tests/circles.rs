//! The resident circle transform against `oxipix_imgproc::hough::hough_circles`: the same circles in the same
//! order. Skipped when there is no GPU adapter.
#![cfg(feature = "imgproc")]

use image::{GrayImage, Luma};
use oxipix_gpu::{GpuChannels, GpuContext, GpuError, hough_circles};
use oxipix_imgproc::hough::{self, CircleParams};
use rstest::{fixture, rstest};

#[fixture]
fn context() -> Option<GpuContext> {
    let ctx = pollster::block_on(GpuContext::new_async());
    if ctx.is_err() {
        eprintln!("skipped: no GPU adapter");
    }
    ctx.ok()
}

/// Bright discs with a hard edge over a ramp that darkens to the right, repeated every `period` pixels.
fn discs(width: u32, height: u32, period: (u32, u32)) -> GrayImage {
    const DISCS: [[f32; 3]; 5] = [
        [40.0, 50.0, 20.0],
        [100.0, 60.0, 28.0],
        [5.0, 90.0, 18.0],
        [130.0, 100.0, 16.0],
        [70.0, 105.0, 15.0],
    ];
    GrayImage::from_fn(width, height, |x, y| {
        let at = [(x % period.0) as f32, (y % period.1) as f32];
        let inside = DISCS
            .iter()
            .any(|d| (at[0] - d[0]).powi(2) + (at[1] - d[1]).powi(2) <= d[2] * d[2]);
        Luma([if inside {
            230
        } else {
            30u8.saturating_sub(at[0] as u8 / 8)
        }])
    })
}

fn params(min_radius: u32, max_radius: u32, votes: u32) -> CircleParams {
    CircleParams {
        min_radius,
        max_radius,
        min_distance: 20.0,
        canny_high: 100.0,
        votes,
    }
}

#[rstest]
#[case::tutorial(140, 110, 15, 35, 60)]
#[case::narrow_radii(140, 110, 16, 20, 40)]
#[case::few_votes(140, 110, 10, 30, 12)]
#[case::many_discs(640, 480, 15, 35, 60)]
#[case::wide(300, 40, 15, 28, 30)]
#[case::tall(40, 200, 15, 20, 20)]
#[case::one_radius(140, 110, 20, 20, 30)]
#[case::tiny(9, 7, 1, 3, 2)]
#[case::empty(0, 0, 1, 3, 2)]
fn resident_circles_equal_the_cpu(
    context: Option<GpuContext>,
    #[case] width: u32,
    #[case] height: u32,
    #[case] min_radius: u32,
    #[case] max_radius: u32,
    #[case] votes: u32,
) {
    let Some(ctx) = context else { return };
    let picture = discs(width, height, (140, 110));
    let p = params(min_radius, max_radius, votes);
    let want = if width == 0 {
        Vec::new()
    } else {
        hough::hough_circles(&picture, &p)
    };
    let resident = ctx.upload(&picture).unwrap();
    // Twice: the second run takes its buffers, with the first run's votes in them, from the pool.
    for _ in 0..2 {
        assert_eq!(hough_circles(&ctx, &resident, &p).unwrap(), want);
    }
    // The cases on the discs are not vacuous.
    if width >= 140 && height >= 100 {
        assert!(!want.is_empty(), "no circles to compare");
    }
    if width == 640 {
        assert!(want.len() > 10, "{want:?}");
    }
}

#[rstest]
fn bad_radii_and_other_pictures_are_refused(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = ctx.upload(&GrayImage::new(32, 32)).unwrap();
    let wide = params(5, 510, 3);
    assert!(matches!(
        hough_circles(&ctx, &picture, &wide),
        Err(GpuError::TooLarge(510))
    ));
    let colour = ctx.create_image(4, 4, GpuChannels::Rgba).unwrap();
    assert!(matches!(
        hough_circles(&ctx, &colour, &params(1, 3, 1)),
        Err(GpuError::UnsupportedChannels(GpuChannels::Rgba))
    ));
    let other = pollster::block_on(GpuContext::new_async()).unwrap();
    let foreign = other.create_image(4, 4, GpuChannels::Gray).unwrap();
    assert!(matches!(
        hough_circles(&ctx, &foreign, &params(1, 3, 1)),
        Err(GpuError::ForeignImage)
    ));
}

#[rstest]
fn a_zero_radius_panics_as_on_the_cpu(context: Option<GpuContext>) {
    let Some(ctx) = context else { return };
    let picture = ctx.upload(&GrayImage::new(8, 8)).unwrap();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        hough_circles(&ctx, &picture, &params(0, 3, 1))
    }));
    assert!(result.is_err());
}
