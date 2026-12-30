//! The bytes that cropping, registering and stitching gave before their row loops were rewritten (OXI-211), as one
//! hash per picture size over a sweep of overlaps, offsets, blend widths and mismatched sizes.

use image::{Rgba, RgbaImage};
use oxipix_core::testing::with_min_elements;
use oxipix_mosaic::{
    OverlapAxis, detect_strip_overlap_zmad, stitch_frames_feathered, stitch_pair_horizontal,
    stitch_pair_vertical, unwarp_quad_rgba,
};
use rstest::rstest;

type Size = (u32, u32);

/// FNV-1a over everything a sweep returned.
struct Hash(u64);

impl Hash {
    fn of(sweep: impl Fn(&mut Self)) -> u64 {
        let mut hash = Self(0xcbf2_9ce4_8422_2325);
        sweep(&mut hash);
        hash.0
    }

    fn add(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0 ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn picture(&mut self, img: &RgbaImage) {
        self.add(&img.width().to_le_bytes());
        self.add(&img.height().to_le_bytes());
        self.add(img.as_raw());
    }
}

/// Different numbers in every channel, the opacity included.
fn noise((w, h): Size, seed: u32) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| {
        let mut v = (x.wrapping_mul(0x9e37_79b1))
            .wrapping_add(y.wrapping_mul(0x85eb_ca6b))
            .wrapping_add(seed.wrapping_mul(0xc2b2_ae35));
        v ^= v >> 15;
        v = v.wrapping_mul(0x2c1b_3c6d);
        Rgba((v ^ (v >> 12)).to_le_bytes())
    })
}

/// Dark text lines on white paper, the same picture for every part that is cut from it.
fn page((w, h): Size, (left, top): Size) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| {
        let (x, y) = (x + left, y + top);
        let ink = y % 19 < 9 && (x / 3 * 7 + y / 3 * 5 + (x / 40) * (y / 19)) % 11 < 4;
        let v = if ink { 30 + (x % 23) as u8 } else { 250 };
        Rgba([v, v.wrapping_add(3), v.wrapping_sub(7), 255])
    })
}

/// The hash with one thread and, with the `parallel` feature, with as many bands as the threads allow.
fn check(want: u64, sweep: impl Fn(&mut Hash)) {
    for min in [usize::MAX, 0] {
        let got = with_min_elements(min, || Hash::of(&sweep));
        assert_eq!(got, want, "observed {got:#018x} with a threshold of {min}");
    }
}

/// Upright quadrilaterals inside, on and over the edge of the picture, with whole and with fractional corners.
#[rstest]
#[case((1, 1), 0xf189_2c8f_40fa_5125)]
#[case((37, 29), 0x5d2c_3807_da31_0965)]
#[case((241, 175), 0x88bd_5685_a265_b655)]
#[case((620, 431), 0x5366_6e69_a6b2_2ba5)]
fn crops(#[case] size: Size, #[case] want: u64) {
    let img = noise(size, 1);
    let (w, h) = (f64::from(size.0), f64::from(size.1));
    check(want, |hash| {
        for (x, y) in [(0.0, 0.0), (w / 10.0, h / 7.0), (-3.0, -2.5), (w, h - 1.0)] {
            for (x, y) in [(x, y), (x.floor(), y.floor())] {
                for (dw, dh) in [(1, 1), (size.0 * 4 / 5 + 1, size.1 / 2 + 1), size] {
                    let (right, bottom) = (x + f64::from(dw), y + f64::from(dh));
                    // The last corner is off by less than a pixel, which still is upright.
                    for off in [0.0, 0.7] {
                        let quad = [(x, y), (right, y), (right, bottom), (x + off, bottom)];
                        hash.picture(&unwarp_quad_rgba(&img, &quad, dw, dh).unwrap());
                    }
                }
            }
        }
    });
}

/// The overlap and the bits of its score.
#[rstest]
#[case(OverlapAxis::Vertical, (1, 40), 0x37bd_096b_86a9_fa13)]
#[case(OverlapAxis::Vertical, (61, 90), 0x9e21_05a4_e3d1_6277)]
#[case(OverlapAxis::Vertical, (247, 175), 0x447c_9215_3b47_7cce)]
#[case(OverlapAxis::Horizontal, (40, 2), 0x61fc_9ede_3b17_ed84)]
#[case(OverlapAxis::Horizontal, (90, 61), 0xe22a_e10b_2600_ec6d)]
#[case(OverlapAxis::Horizontal, (175, 247), 0x14a9_d5a6_a803_19a6)]
fn overlaps(#[case] axis: OverlapAxis, #[case] size: Size, #[case] want: u64) {
    let (extent, step): (u32, fn(u32) -> Size) = match axis {
        OverlapAxis::Vertical => (size.1, |by| (0, by)),
        OverlapAxis::Horizontal => (size.0, |by| (by, 0)),
    };
    let first = page(size, (0, 0));
    let blank = RgbaImage::from_pixel(size.0, size.1, Rgba([250, 251, 249, 255]));
    let mut seconds: Vec<RgbaImage> = [extent / 3, extent / 2, extent - 13]
        .map(|by| page((size.0 + 2, size.1 + 5), step(by)))
        .into();
    seconds.extend([noise(size, 4), blank, noise((size.0, size.1 / 2 + 1), 5)]);
    check(want, |hash| {
        for second in &seconds {
            for (least, most) in [(0.05, 0.6), (0.0, 1.0), (0.4, 0.45), (0.5, 0.1)] {
                let (overlap, score) = detect_strip_overlap_zmad(&first, second, axis, least, most);
                hash.add(&overlap.to_le_bytes());
                hash.add(&score.to_bits().to_le_bytes());
            }
        }
    });
}

type Stitch = fn(&RgbaImage, &RgbaImage, u32) -> Result<RgbaImage, oxipix_mosaic::MosaicError>;

#[rstest]
#[case(stitch_pair_vertical, (1, 1), 0xa331_a1ba_b778_9854)]
#[case(stitch_pair_vertical, (37, 29), 0x9e51_93d8_fb7a_5d85)]
#[case(stitch_pair_vertical, (241, 175), 0x7c02_4292_22ea_b4b3)]
#[case(stitch_pair_horizontal, (1, 1), 0x43fd_2aee_5b5a_091b)]
#[case(stitch_pair_horizontal, (37, 29), 0xfc26_afe7_69f7_85d1)]
#[case(stitch_pair_horizontal, (241, 175), 0xb0d2_2a6d_f472_b826)]
fn pairs(#[case] stitch: Stitch, #[case] (w, h): Size, #[case] want: u64) {
    let first = noise((w, h), 1);
    let seconds = [(w, h), (w + 9, h + 4), (w / 2 + 1, h), (w, h / 2 + 1)].map(|s| noise(s, 2));
    check(want, |hash| {
        for second in &seconds {
            for overlap in [0, 1, 2, 7, 16, 29, 97, 1000] {
                hash.picture(&stitch(&first, second, overlap).unwrap());
            }
        }
    });
}

#[rstest]
#[case((1, 1), 0x2204_260c_d7f4_db8d)]
#[case((37, 29), 0xad2a_ce26_4630_c7e9)]
#[case((241, 175), 0xdd79_4a0e_1744_b780)]
fn frames(#[case] (w, h): Size, #[case] want: u64) {
    let pictures = [(w, h), (w, h), (w / 2 + 1, h + 3), (w + 5, h / 2 + 1)];
    let [a, b, c, d] = [1, 2, 3, 4].map(|k| noise(pictures[k - 1], k as u32));
    let (right, down) = (i64::from(w), i64::from(h));
    let layouts = [
        vec![(&a, 0, 0)],
        vec![(&a, 0, 0), (&b, 0, down * 2 / 3)],
        vec![(&a, 0, 0), (&b, right * 2 / 3, 0)],
        vec![(&a, 5, 3), (&b, -right / 3, down / 4), (&c, right / 4, -7)],
        vec![
            (&d, 0, 0),
            (&c, 3, 2),
            (&b, right + 6, down + 2),
            (&a, 1, 1),
        ],
    ];
    check(want, |hash| {
        for layout in &layouts {
            for blend in [0, 1, 3, 24, 1000, u32::MAX] {
                hash.picture(&stitch_frames_feathered(layout, blend).unwrap());
            }
        }
    });
}
