//! `features::fast` against corner lists recorded from OpenCV 5.1.0's `cv::FAST` (`TYPE_9_16`): the number of
//! corners and the FNV-1a hash of `x, y, response` (little-endian `u32`s) in output order. The pictures are
//! generated here; their own hashes are checked first.

use image::GrayImage;
use oxipix_imgproc::features::{fast, fast9, suppress_non_max};
use rstest::rstest;

const G: u32 = 0x9e37_79b9;

fn mix(mut z: u32) -> u32 {
    z ^= z >> 16;
    z = z.wrapping_mul(0x7feb_352d);
    z ^= z >> 15;
    z = z.wrapping_mul(0x846c_a68b);
    z ^ (z >> 16)
}

fn fnv(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn noise(w: u32, h: u32, seed: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| {
        image::Luma([(mix(seed.wrapping_add((y * w + x).wrapping_mul(G))) >> 24) as u8])
    })
}

/// A gradient with 400 rectangles and noise of four levels either way.
fn scene(w: u32, h: u32, seed: u32) -> GrayImage {
    let mut image = GrayImage::from_fn(w, h, |x, y| {
        image::Luma([64 + (((x + 2 * y) >> 3) % 64) as u8])
    });
    let mut calls = 0u32;
    let mut next = || {
        calls += 1;
        mix(seed.wrapping_add(G.wrapping_mul(calls - 1)))
    };
    for _ in 0..400 {
        let (rw, rh) = (4 + next() % 37, 4 + next() % 37);
        let (x0, y0) = (next() % w, next() % h);
        let value = (next() % 256) as u8;
        for y in y0..h.min(y0 + rh) {
            for x in x0..w.min(x0 + rw) {
                image.put_pixel(x, y, image::Luma([value]));
            }
        }
    }
    for (i, v) in (0u32..).zip(image.iter_mut()) {
        let shake = mix((seed ^ 0xa5a5_a5a5).wrapping_add(i.wrapping_mul(G))) % 9;
        *v = (u32::from(*v) + shake).saturating_sub(4).min(255) as u8;
    }
    image
}

#[rstest]
#[case(scene, (64, 48, 1), 0x68c3_23cc_c61e_97e5)]
#[case(scene, (320, 240, 2), 0x3d85_f170_caf8_ff16)]
#[case(noise, (97, 61, 3), 0x2cf4_b26b_43aa_112d)]
#[case(scene, (640, 480, 4), 0x60e3_52a6_3564_3645)]
fn the_generators_reproduce_the_recorded_pictures(
    #[case] picture: fn(u32, u32, u32) -> GrayImage,
    #[case] (w, h, seed): (u32, u32, u32),
    #[case] hash: u64,
) {
    assert_eq!(fnv(picture(w, h, seed).into_raw()), hash);
}

#[rstest]
#[case::scene_64_t20_nms1(scene, (64, 48, 1), 20, true, (60, 0x2961ef2f06e12598))]
#[case::scene_64_t20_nms0(scene, (64, 48, 1), 20, false, (229, 0x62ff9b12802e13b6))]
#[case::scene_64_t40_nms1(scene, (64, 48, 1), 40, true, (50, 0x459115fb8f059dee))]
#[case::scene_64_t40_nms0(scene, (64, 48, 1), 40, false, (184, 0x070d061ccb9a7b5d))]
#[case::scene_320_t20_nms1(scene, (320, 240, 2), 20, true, (874, 0xe38ba3e19d4d5f0a))]
#[case::scene_320_t20_nms0(scene, (320, 240, 2), 20, false, (4634, 0x8acd5c8abce1e637))]
#[case::scene_320_t40_nms1(scene, (320, 240, 2), 40, true, (740, 0x056a569f101c52ad))]
#[case::scene_320_t40_nms0(scene, (320, 240, 2), 40, false, (3657, 0x76494119ad1320ce))]
#[case::noise_97_t20_nms1(noise, (97, 61, 3), 20, true, (499, 0xcde83ff39b0a9fc2))]
#[case::noise_97_t20_nms0(noise, (97, 61, 3), 20, false, (1262, 0x39ec14582aef862f))]
#[case::noise_97_t40_nms1(noise, (97, 61, 3), 40, true, (389, 0x1d4ee0aa69b5c020))]
#[case::noise_97_t40_nms0(noise, (97, 61, 3), 40, false, (685, 0x73d0103e853e211a))]
#[case::scene_640_t20_nms1(scene, (640, 480, 4), 20, true, (1564, 0xa2a542c7a7147875))]
#[case::scene_640_t20_nms0(scene, (640, 480, 4), 20, false, (7695, 0x04a78b548a979eac))]
#[case::scene_640_t40_nms1(scene, (640, 480, 4), 40, true, (1267, 0x31bc3f2096239319))]
#[case::scene_640_t40_nms0(scene, (640, 480, 4), 40, false, (6055, 0x73a68bfd125175ad))]
fn corners_responses_and_order_equal_opencv(
    #[case] picture: fn(u32, u32, u32) -> GrayImage,
    #[case] (w, h, seed): (u32, u32, u32),
    #[case] threshold: u8,
    #[case] suppress: bool,
    #[case] (count, hash): (usize, u64),
) {
    let image = picture(w, h, seed);
    let corners = fast(&image, threshold, suppress);
    assert_eq!(corners.len(), count);
    let bytes = corners
        .iter()
        .flat_map(|c| [c.x, c.y, c.score])
        .flat_map(u32::to_le_bytes);
    assert_eq!(fnv(bytes), hash);
    if suppress {
        assert_eq!(suppress_non_max(&fast9(&image, threshold), w, h), corners);
    }
}
