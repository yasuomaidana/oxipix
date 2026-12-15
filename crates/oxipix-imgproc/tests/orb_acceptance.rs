//! What ORB adds over FAST + BRIEF, and the inputs that have no keypoints. Parity with OpenCV, rotated and
//! scaled pictures included, is checked in `orb_golden.rs`.

use image::{GrayImage, Luma};
use oxipix_imgproc::features::{self, Descriptor, match_nearest};
use oxipix_imgproc::orb::{
    KeyPoint, OrbError, OrbParams, orb_compute, orb_detect, orb_detect_and_compute,
    orb_detect_and_compute_masked,
};
use rstest::rstest;

mod common;
#[path = "common/pictures.rs"]
mod pictures;

/// Keypoint positions and their descriptors.
type Features = (Vec<(f32, f32)>, Vec<Descriptor>);

/// The share of the matches between a picture and its quarter turn that land within 3 pixels.
fn inliers(
    a: &[(f32, f32)],
    b: &[(f32, f32)],
    da: &[Descriptor],
    db: &[Descriptor],
    size: (u32, u32),
) -> f32 {
    let matches = match_nearest(da, db, 64);
    let (cx, cy) = ((size.0 - 1) as f32 / 2.0, (size.1 - 1) as f32 / 2.0);
    let good = matches
        .iter()
        .filter(|(i, j, _)| {
            let (x, y) = a[*i];
            // A quarter turn: (dx, dy) goes to (-dy, dx).
            let (u, v) = (cx - (y - cy), cy + (x - cx));
            (b[*j].0 - u).hypot(b[*j].1 - v) <= 3.0
        })
        .count();
    good as f32 / matches.len().max(1) as f32
}

fn orb(image: &GrayImage) -> Features {
    let (keypoints, descriptors) = orb_detect_and_compute(image, &OrbParams::default()).unwrap();
    (keypoints.iter().map(|k| (k.x, k.y)).collect(), descriptors)
}

/// The 500 strongest FAST corners and their axis-aligned BRIEF, sampled at the points of a fixed grid.
fn upright(image: &GrayImage) -> Features {
    let (w, h) = image.dimensions();
    let inside = |v: u32, side: u32| v >= features::MARGIN && v < side - features::MARGIN;
    let corners = features::fast(image, 20, true)
        .into_iter()
        .filter(|c| inside(c.x, w) && inside(c.y, h))
        .collect();
    let points: Vec<(u32, u32)> = features::strongest(corners, 500)
        .iter()
        .map(|c| (c.x, c.y))
        .collect();
    let pairs: Vec<features::Pair> = (0..256u32)
        .map(|i| {
            let at = |n: u32| common::mix32(i * 4 + n) % 27;
            (at(0), at(1), at(2), at(3))
        })
        .collect();
    let descriptors = features::brief(image, &points, &pairs);
    (
        points.iter().map(|&(x, y)| (x as f32, y as f32)).collect(),
        descriptors,
    )
}

#[test]
fn orientation_is_what_survives_a_quarter_turn() {
    let image = pictures::input("building", 0, 0, 0);
    let turned = pictures::transform(&image, "rot90");
    let size = image.dimensions();
    let share = |describe: fn(&GrayImage) -> Features| {
        let ((a, da), (b, db)) = (describe(&image), describe(&turned));
        inliers(&a, &b, &da, &db, size)
    };
    let (with, without) = (share(orb), share(upright));
    // 0.66 here, which is also OpenCV's share: its keypoints and descriptors of both pictures are the same.
    assert!(with > 0.6, "{with}");
    assert!(without < with / 2.0, "{without} against {with}");
}

#[rstest]
#[case((0, 0), 500)]
#[case((1, 1), 500)]
#[case((62, 62), 500)]
#[case((640, 480), 0)]
fn some_inputs_have_no_keypoints(#[case] (w, h): (u32, u32), #[case] n_features: usize) {
    let image = pictures::scene(w.max(1), h.max(1), 1);
    let image = if w == 0 { GrayImage::new(0, 0) } else { image };
    let params = OrbParams {
        n_features,
        ..OrbParams::default()
    };
    let (keypoints, descriptors) = orb_detect_and_compute(&image, &params).unwrap();
    assert!(keypoints.is_empty() && descriptors.is_empty());
}

#[rstest]
#[case(2)]
#[case(25)]
#[case(64)]
fn other_patch_sizes_give_the_same_result_every_time(#[case] patch_size: u32) {
    let image = pictures::scene(320, 240, 2);
    let params = OrbParams {
        patch_size,
        ..OrbParams::default()
    };
    let run = || orb_detect_and_compute(&image, &params).unwrap();
    assert_eq!(run(), run());
}

#[test]
fn bad_inputs_are_refused() {
    let image = GrayImage::new(100, 100);
    let params = OrbParams {
        wta_k: 4,
        ..OrbParams::default()
    };
    let refused = Err(OrbError::UnsupportedWtaK(4));
    assert_eq!(orb_detect(&image, &params), refused);
    assert_eq!(
        orb_compute(&image, &mut Vec::new(), &params),
        Err(OrbError::UnsupportedWtaK(4))
    );
    assert!(orb_detect_and_compute(&image, &params).is_err());
    let mask = GrayImage::from_pixel(10, 10, Luma([255]));
    let masked = orb_detect_and_compute_masked(&image, Some(&mask), &OrbParams::default());
    assert_eq!(masked, Err(OrbError::MaskSize));
}

/// Keypoints a caller made up: on a level that has no pixel, or on a level far from where they were found.
#[test]
fn compute_describes_keypoints_from_anywhere() {
    let image = pictures::scene(100, 100, 3);
    let at = |octave| KeyPoint {
        x: 40.0,
        y: 60.0,
        size: 31.0,
        angle: 45.0,
        response: 0.0,
        octave,
    };
    let params = OrbParams {
        edge_threshold: 0,
        ..OrbParams::default()
    };
    let mut keypoints = vec![at(30), at(5), at(0)];
    let descriptors = orb_compute(&image, &mut keypoints, &params).unwrap();
    assert_eq!(keypoints, [at(0), at(5), at(30)]);
    assert_eq!(descriptors.len(), 3);
    assert_eq!(descriptors[2], Descriptor::default());
    let refused = orb_compute(&image, &mut vec![at(64)], &params);
    assert_eq!(refused, Err(OrbError::InvalidOctave(64)));
}

/// Levels that round to no pixel at all, which OpenCV asserts on.
#[rstest]
#[case(1, 1)]
#[case(3, 200)]
#[case(200, 3)]
#[case(70, 70)]
fn levels_without_pixels_are_skipped(#[case] w: u32, #[case] h: u32) {
    let params = OrbParams {
        scale_factor: 4.0,
        n_levels: 12,
        edge_threshold: 0,
        ..OrbParams::default()
    };
    let (keypoints, _) = orb_detect_and_compute(&pictures::scene(w, h, 5), &params).unwrap();
    assert!(keypoints.iter().all(|k| k.octave < 4));
}
