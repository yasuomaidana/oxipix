use super::*;
use blocks::Comparison;
use homography::IDENTITY;
use image::{Rgba, imageops::crop_imm};
use oxipix_core::testing::noise;
use rstest::rstest;
use scenes::{
    Pages, Run, corner_error, handheld, invoice, long_invoice, photos, photos_in,
    small_print_bought_again, truth, two_pages,
};

fn rgba(gray: &GrayImage) -> RgbaImage {
    RgbaImage::from_fn(gray.width(), gray.height(), |x, y| {
        let v = gray.get_pixel(x, y).0[0];
        Rgba([v, v, v, 255])
    })
}

/// Frames cut from one textured scene at the given left edges.
fn scene_frames(lefts: &[u32], (w, h): (u32, u32)) -> (GrayImage, Vec<RgbaImage>) {
    let scene = noise(lefts.iter().max().unwrap() + w, h, 21);
    let frames = lefts
        .iter()
        .map(|x| rgba(&crop_imm(&scene, *x, 0, w, h).to_image()))
        .collect();
    (scene, frames)
}

#[test]
fn overlapping_frames_are_stitched_into_the_scene() {
    let (scene, frames) = scene_frames(&[0, 110, 220], (160, 120));
    let refs: Vec<&RgbaImage> = frames.iter().collect();
    let out = stitch_panorama(&refs).unwrap();
    assert!(
        out.width().abs_diff(380) <= 2 && out.height().abs_diff(120) <= 2,
        "{:?}",
        out.dimensions()
    );
    let (mut sum, mut count) = (0u64, 0u64);
    for y in 4..116 {
        for x in 4..376 {
            let got = u64::from(out.get_pixel(x, y)[0]);
            sum += got.abs_diff(u64::from(scene.get_pixel(x, y).0[0]));
            count += 1;
        }
    }
    assert!(sum / count < 6, "mean error {}", sum / count);
}

#[test]
fn canvas_not_reached_by_any_frame_stays_white() {
    let scene = noise(330, 190, 21);
    let a = rgba(&crop_imm(&scene, 0, 0, 160, 120).to_image());
    let b = rgba(&crop_imm(&scene, 110, 60, 160, 120).to_image());
    let out = stitch_panorama(&[&a, &b]).unwrap();
    assert_eq!(out.dimensions(), (270, 180));
    assert_eq!(out.get_pixel(269, 2), &image::Rgba([255, 255, 255, 255]));
    assert_eq!(out.get_pixel(2, 177), &image::Rgba([255, 255, 255, 255]));
}

#[test]
fn one_frame_is_returned_and_no_frames_is_an_error() {
    let (_, frames) = scene_frames(&[0], (50, 50));
    assert_eq!(stitch_panorama(&[&frames[0]]).unwrap(), frames[0]);
    assert!(matches!(
        stitch_panorama(&[]),
        Err(MosaicError::InvalidDimensions { .. })
    ));
}

#[test]
fn unrelated_or_tiny_frames_do_not_stitch() {
    let (a, b) = (rgba(&noise(120, 90, 1)), rgba(&noise(120, 90, 2)));
    let err = stitch_panorama(&[&a, &b]).unwrap_err();
    assert_eq!(
        err.to_string(),
        "Registration or homography error: Frames 0 and 1 share too few features"
    );
    let tiny = RgbaImage::new(20, 20);
    assert!(stitch_panorama(&[&tiny, &tiny]).is_err());
}

#[test]
fn implausible_canvases_are_rejected() {
    let id = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let far = [1.0, 0.0, 1.0e6, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    assert!(canvas(&[(10, 10), (10, 10)], &[id, far]).is_err());
    let vanishing = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
    assert!(canvas(&[(10, 10)], &[vanishing]).is_err());
    let folded = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.3, 0.0, -1.0];
    assert!(canvas(&[(10, 10); 2], &[id, folded]).is_err());
    let a = RgbaImage::new(4, 4);
    assert!(blend(&[&a], &[[0.0; 9]], (4, 4)).is_err());
}

/// A frame without a white pixel.
fn grey_frame(w: u32, h: u32) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| {
        let v = 20 + (scenes::hash(x, y) % 200) as u8;
        Rgba([v, v, v, 255])
    })
}

#[test]
fn a_large_frame_keeps_its_outermost_pixels() {
    let frame = grey_frame(2100, 2048);
    let out = blend(&[&frame], &[IDENTITY], frame.dimensions()).unwrap();
    assert!(
        out == frame,
        "the blended picture differs from its only frame"
    );
}

/// A refitted map is never exact: at 2480x3508 it put column 0 of the second frame at -0.011, where a frame has no
/// pixels to read. Whatever the rounding, every row and column of both frames has to be there.
#[rstest]
#[case::left_and_up(-0.01, -0.01)]
#[case::right_and_down(0.01, 0.01)]
#[case::almost_half_a_pixel(-0.45, 0.45)]
fn a_frame_a_little_off_the_pixels_keeps_its_edges(#[case] x: f64, #[case] y: f64) {
    let frame = grey_frame(90, 70);
    let mut off = IDENTITY;
    (off[2], off[5]) = (x, 50.0 + y);
    let maps = [IDENTITY, off];
    let (left, top, w, h) = canvas(&[(90, 70); 2], &maps).unwrap();
    assert_eq!((left, top, w, h), (0, 0, 90, 120));
    let out = blend(&[&frame, &frame], &maps, (w, h)).unwrap();
    let white = out.pixels().filter(|p| p[0] == 255).count();
    assert_eq!(white, 0);
}

/// The registration of `frames`, as `stitch_panorama` does it.
fn maps(frames: &[RgbaImage]) -> Result<Vec<Mat3>, (usize, OverlapRefusal)> {
    register_all(&frames.iter().map(Frame::new).collect::<Vec<_>>())
}

/// Checks every corner of every frame against its true place, and the canvas against the true canvas.
fn assert_registered(frames: &[RgbaImage], truth: &[Mat3], pixels: f64) {
    let found = maps(frames).expect("overlapping frames");
    let size = frames[0].dimensions();
    let errors: Vec<f64> = found
        .iter()
        .zip(truth)
        .map(|(a, b)| corner_error(a, b, size))
        .collect();
    assert!(errors.iter().all(|e| *e <= pixels), "{errors:.2?}");
    let sizes = vec![size; frames.len()];
    let (_, _, w, h) = canvas(&sizes, &found).unwrap();
    let (_, _, true_w, true_h) = canvas(&sizes, truth).unwrap();
    let slack = pixels.ceil() as u32 + 1;
    assert!(w.abs_diff(true_w) <= slack && h.abs_diff(true_h) <= slack);
}

/// Issue #96: the strongest corners of an unevenly lit page are where the light is best, not in the shared strip.
/// Frames cut from one picture give that picture back, to its outermost pixels.
#[rstest]
#[case(1240, 1754)]
#[case(2480, 3508)]
#[case(4000, 3000)]
fn parts_of_an_unevenly_lit_page_give_the_page(#[case] w: u32, #[case] h: u32) {
    let (page, part, step) = (scenes::page(w, h), h * 3 / 5, h * 2 / 5);
    let cut = |top, height| crop_imm(&page, 0, top, w, height).to_image();
    let out = stitch_panorama(&[&cut(0, part), &cut(step, part)]).unwrap();
    assert_eq!(out.dimensions(), (w, step + part));
    assert!(out == cut(0, step + part), "a pixel differs from the page");
}

/// The shorter side of a strip needs 35 pixels, however long the other one is.
#[test]
fn a_long_strip_is_not_reduced_away() {
    let (scene, frames) = scene_frames(&[0, 1500], (3000, 60));
    let out = stitch_panorama(&[&frames[0], &frames[1]]).unwrap();
    assert!(out == rgba(&scene), "a pixel differs from the scene");
}

/// The picture of five photos against the paper itself, taken from where the first photo was.
#[test]
fn five_photos_show_every_row_of_the_invoice_once() {
    let (shots, rows) = (handheld((660, 880), 5, 0.25, 5.0), invoice(200, 1));
    let frames = photos(&shots, &rows);
    let out = stitch_panorama(&frames.iter().collect::<Vec<_>>()).unwrap();
    let (left, top, w, h) = canvas(&[(660, 880); 5], &truth(&shots)).unwrap();
    assert!(out.width().abs_diff(w) <= 9 && out.height().abs_diff(h) <= 9);
    let to_paper = shots[0].to_paper();
    let paper = RgbaImage::from_fn(out.width(), out.height(), |x, y| {
        let at = (f64::from(x) + left as f64, f64::from(y) + top as f64);
        let (u, v) = apply(&to_paper, at);
        let ink = scenes::printed(&rows, u, v);
        Rgba([if ink { scenes::DARK } else { scenes::BLANK } as u8; 4])
    });
    let (out, paper) = (Frame::new(&out), Frame::new(&paper));
    // Four small errors in a row put the last photo up to 8 pixels off.
    let seen = Comparison::new(&out, &paper, &IDENTITY).unwrap().run(8);
    let alike = seen.alike.len();
    assert!(
        seen.compared > 150 && seen.share() > 0.9,
        "{alike} of {}",
        seen.compared
    );
}

#[test]
fn the_error_names_the_pair_that_does_not_overlap() {
    let (_, mut frames) = scene_frames(&[0, 110, 500, 610], (160, 120));
    assert_eq!(maps(&frames).unwrap_err(), (1, OverlapRefusal::NoOverlap));
    frames.truncate(2);
    assert!(maps(&frames).is_ok());
}

/// Handheld photos of a long invoice: turned, a little askew, unevenly lit and noisy. The limits are far below the
/// 5 % that a reader of the picture needs.
#[rstest]
#[case::two_with_a_fifth_shared(2, 0.20, 5.0, 2.0)]
#[case::turned_further(2, 0.25, 12.0, 2.0)]
fn handheld_photos_of_an_invoice_register(
    #[case] count: u32,
    #[case] overlap: f64,
    #[case] tilt: f64,
    #[case] pixels: f64,
) {
    let shots = handheld((660, 880), count, overlap, tilt);
    let frames = photos(&shots, &invoice(200, 1));
    assert_registered(&frames, &truth(&shots), pixels);
}

/// Rows in light grey are print like any other.
#[test]
fn photos_of_faint_print_register() {
    let shots = handheld((660, 880), 2, 0.3, 4.0);
    let frames = photos_in(&shots, &invoice(200, 1), &|_| 160.0);
    assert_registered(&frames, &truth(&shots), 2.0);
}

/// Overexposed paper has no noise, and the paper beside it has: neither is print.
#[test]
fn photos_that_are_overexposed_in_part_register() {
    let shots = handheld((660, 880), 2, 0.3, 4.0);
    let mut frames = photos(&shots, &invoice(200, 1));
    for level in frames
        .iter_mut()
        .flat_map(|f| f.pixels_mut())
        .flat_map(|p| &mut p.0[..3])
    {
        *level = (f32::from(*level) * 1.3).min(255.0) as u8;
    }
    assert_registered(&frames, &truth(&shots), 2.0);
}

/// Every usual size of photo is compared at three megapixels or more, or as it is when it has less.
#[rstest]
#[case::two_megapixels((1200, 1600), 1.0)]
#[case::three((1500, 2000), 1.0)]
#[case::five((1944, 2592), 1.0)]
#[case::eight((3264, 2448), 1.632)]
#[case::nine((2268, 4032), 1.746)]
#[case::twelve((3000, 4000), 2.0)]
#[case::thirteen((4160, 3120), 2.0)]
#[case::sixteen((3472, 4624), 2.0)]
#[case::twenty_four((4284, 5712), 2.0)]
#[case::forty_eight((6048, 8064), 4.0)]
fn frames_keep_enough_detail(#[case] (w, h): (u32, u32), #[case] shrink: f64) {
    let frame = Frame::new(&RgbaImage::new(w, h));
    assert!((frame.shrink - shrink).abs() < 0.001, "{}", frame.shrink);
    let pixels = frame.picture.width() * frame.picture.height();
    assert!(pixels > 2_990_000 || pixels == w * h, "{pixels}");
}

/// A wrong panorama is worse than none.
#[rstest]
#[case::no_overlap(-0.1, 400, false, OverlapRefusal::NoOverlap)]
#[case::one_row_again_and_again(0.25, 1, false, OverlapRefusal::Ambiguous)]
#[case::five_rows_again_and_again(0.25, 5, false, OverlapRefusal::Ambiguous)]
#[case::the_same_goods_at_other_prices(0.25, 400, true, OverlapRefusal::Ambiguous)]
#[case::the_same_goods_without_overlap(-0.1, 400, true, OverlapRefusal::NoOverlap)]
fn frames_without_one_clear_place_are_refused(
    #[case] overlap: f64,
    #[case] period: usize,
    #[case] same_goods: bool,
    #[case] refusal: OverlapRefusal,
) {
    let goods = invoice(period as u32, 1);
    let rows: Vec<String> = (0..400)
        .map(|i| &goods[i % period])
        .map(|row| match same_goods {
            true => format!("AGUA 1 KG                   1{}", &row[29..]),
            false => row.clone(),
        })
        .collect();
    let frames = photos(&handheld((660, 880), 2, overlap, 4.0), &rows);
    assert_eq!(maps(&frames).unwrap_err(), (0, refusal));
}

/// Pairs that agree in most of what a wrong map lays over each other. A stitch would lose, repeat or merge rows.
#[rstest]
#[case::bought_again(long_invoice(Run::BoughtAgain { rows: 5, same_price: true }))]
#[case::at_other_prices(long_invoice(Run::BoughtAgain { rows: 7, same_price: false }))]
#[case::but_for_one_digit(long_invoice(Run::Alone { rows: 5, other_digit: true }))]
#[case::below_a_thin_overlap(long_invoice(Run::BelowOverlap { rows: 8 }))]
#[case::three_rows_alone(long_invoice(Run::Alone { rows: 3, other_digit: false }))]
#[case::one_row_shared(long_invoice(Run::OneRowShared))]
#[case::rows_then_blank(two_pages(Pages::RowsThenBlank { rows: 5 }, false))]
#[case::rows_then_blank_reversed(two_pages(Pages::RowsThenBlank { rows: 5 }, true))]
#[case::a_form_filled_in_twice(two_pages(Pages::Form { digits: 2 }, false))]
#[case::half_empty_form(two_pages(Pages::FormHalfEmpty, false))]
#[case::faint_rows_below_one_heading(two_pages(Pages::FaintBelowHeading { ink: 210.0 }, false))]
#[case::fainter_rows_below_one_heading(two_pages(Pages::FaintBelowHeading { ink: 218.0 }, false))]
#[case::one_amount_in_a_page_of_small_print(small_print_bought_again())]
fn frames_that_disagree_somewhere_are_refused(#[case] frames: Vec<RgbaImage>) {
    assert_eq!(maps(&frames).err(), Some((0, OverlapRefusal::NoOverlap)));
}

/// Two photos of a pattern of blocks whose distance to it changes by `lean`, in opposite directions, from the middle
/// to the edges. Three per cent is usual for photos by hand.
#[rstest]
#[case::steady(-0.05, None)]
#[case::from_low_above(-0.2, Some((0, OverlapRefusal::NoOverlap)))]
fn extreme_perspective_is_refused(
    #[case] lean: f64,
    #[case] refusal: Option<(usize, OverlapRefusal)>,
) {
    let shot = |i: u32| scenes::Shot {
        size: (480, 360),
        span: 400.0,
        centre: (200.0 + 200.0 * f64::from(i), 300.0),
        tilt: 0.0,
        lean: [(lean, lean), (-lean, -lean)][i as usize],
        shade: 0.2,
        noise: 6,
        seed: 1 + i,
    };
    let blocks = |x: f64, y: f64| match scenes::hash((x / 9.0) as u32, (y / 9.0) as u32) % 2 {
        0 => scenes::DARK,
        _ => scenes::BLANK,
    };
    let frames = [0, 1].map(|i| shot(i).take(&blocks, 1e4));
    assert_eq!(maps(&frames).err(), refusal);
}

#[test]
fn the_checked_form_names_the_two_frames_and_the_reason() {
    let (_, mut frames) = scene_frames(&[0, 110], (160, 120));
    frames.push(rgba(&noise(160, 120, 2)));
    let refs: Vec<&RgbaImage> = frames.iter().collect();
    assert_eq!(
        try_stitch_panorama(&refs[..2]).unwrap(),
        stitch_panorama(&refs[..2]).unwrap()
    );
    let error = try_stitch_panorama(&refs).unwrap_err();
    let refusal = OverlapRefusal::NoOverlap;
    assert!(
        matches!(error, PanoramaError::Refused { first: 1, refusal: r } if r == refusal),
        "{error:?}"
    );
    assert_eq!(
        error.to_string(),
        "Frames 1 and 2: no part of them shows the same"
    );
    let error = try_stitch_panorama(&[]).unwrap_err();
    assert!(matches!(
        error,
        PanoramaError::Mosaic(MosaicError::InvalidDimensions { .. })
    ));
}

#[test]
fn an_ambiguous_offset_is_named_in_the_error() {
    let rows: Vec<String> = vec![invoice(1, 1).remove(0); 100];
    let frames = photos(&handheld((600, 800), 2, 0.3, 0.0), &rows);
    assert_eq!(
        stitch_panorama(&[&frames[0], &frames[1]])
            .unwrap_err()
            .to_string(),
        "Registration or homography error: Frames 0 and 1 look the same at more than one offset"
    );
}
