//! The staged path with candidates computed here, as a GPU would, against the whole CPU detector.

use super::super::OrbScore;
use super::*;
use crate::detect::features::fast;
use crate::testing::noise;
use image::{GrayImage, Luma};
use rstest::rstest;

/// What a GPU reports for every level: the corners inside the border with their integer sums.
fn candidates(image: &GrayImage, plan: &Plan, params: &OrbParams) -> Vec<Vec<Candidate>> {
    let pyramid = level::Pyramid::new(image, None, params, params.n_levels);
    let patch = angle::Patch::new(params.patch_size);
    pyramid
        .levels
        .iter()
        .zip(&plan.levels)
        .map(|(level, shape)| {
            assert_eq!(level.image.dimensions(), (shape.width, shape.height));
            fast(&level.image, params.fast_threshold, true)
                .into_iter()
                .map(|c| {
                    let at = (c.x as isize, c.y as isize);
                    let (m01, m10) = patch.moments(level, at);
                    Candidate {
                        x: c.x,
                        y: c.y,
                        score: c.score,
                        sums: harris::sums(level, at),
                        moments: (m01, m10),
                    }
                })
                .collect()
        })
        .collect()
}

#[rstest]
#[case(OrbParams::default(), false)]
#[case(OrbParams { score: OrbScore::Fast, ..OrbParams::default() }, false)]
#[case(OrbParams { first_level: 2, n_features: 100, ..OrbParams::default() }, false)]
#[case(OrbParams::default(), true)]
#[case(OrbParams { edge_threshold: 0, patch_size: 25, ..OrbParams::default() }, true)]
fn staged_keypoints_equal_the_detector(#[case] params: OrbParams, #[case] masked: bool) {
    let image = noise(160, 120, 5);
    let mask = masked.then(|| GrayImage::from_fn(160, 120, |x, y| Luma([u8::from(x + y < 200)])));
    let plan = Plan::new(image.dimensions(), &params);
    let mut found = candidates(&image, &plan, &params);
    found.iter_mut().for_each(|level| level.reverse());
    let want = crate::orb::orb_detect_and_compute_masked(&image, mask.as_ref(), &params).unwrap();
    assert_eq!(keypoints(&plan, found, mask.as_ref(), &params), want.0);
}

#[test]
fn sampling_packs_the_turned_pattern_around_the_keypoint() {
    let params = OrbParams::default();
    let sampler = Sampler::new(&params);
    let k = KeyPoint {
        x: 24.0,
        y: 36.0,
        size: 31.0,
        angle: 0.0,
        response: 0.0,
        octave: 1,
    };
    let mut offsets = [0u32; 512];
    assert_eq!(sampler.sample(&k, 1.2, &mut offsets), (20, 30));
    // The first pattern point is (8, -3).
    assert_eq!(offsets[0], 8 | (0xfffd << 16));
    assert_eq!(blur_taps().len(), 4);
    assert_eq!(blur_is_fused(), math::filters_fuse());
}
