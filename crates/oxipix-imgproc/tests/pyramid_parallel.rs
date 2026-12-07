//! Integration tests exercising `pyr_down` above the Apple parallel dispatch threshold.

use image::{ImageBuffer, Pixel};
use oxipix_imgproc::pyramid::pyr_down;

/// Mirrors `i` into `0..len` without repeating the edge pixel (`BORDER_REFLECT_101`).
fn reflect_101(i: isize, len: isize) -> usize {
    let mut idx = i;
    while len > 1 && !(0..len).contains(&idx) {
        idx = if idx < 0 { -idx } else { 2 * (len - 1) - idx };
    }
    if len == 1 { 0 } else { idx as usize }
}

/// Computes the exact `[1 4 6 4 1]` integer separable `pyrDown` reference over `src`.
fn reference_pyr_down<P: Pixel<Subpixel = u8>>(src: &ImageBuffer<P, Vec<u8>>) -> Vec<u8> {
    let (w, h) = (src.width() as usize, src.height() as usize);
    let cn = usize::from(P::CHANNEL_COUNT);
    let (out_w, out_h) = (w.div_ceil(2), h.div_ceil(2));
    let raw = src.as_raw();
    let weights = [1u32, 4, 6, 4, 1];
    let mut out = vec![0u8; out_w * out_h * cn];
    let mut row_sums = vec![0u32; w * cn];
    for oy in 0..out_h {
        row_sums.fill(0);
        for (ky, &wy) in weights.iter().enumerate() {
            let sy = reflect_101(2 * oy as isize + ky as isize - 2, h as isize);
            let src_row = &raw[sy * w * cn..(sy + 1) * w * cn];
            for (acc, &px) in row_sums.iter_mut().zip(src_row.iter()) {
                *acc += wy * u32::from(px);
            }
        }
        let dst_row = &mut out[oy * out_w * cn..(oy + 1) * out_w * cn];
        for ox in 0..out_w {
            for c in 0..cn {
                let mut sum = 128u32;
                for (kx, &wx) in weights.iter().enumerate() {
                    let sx = reflect_101(2 * ox as isize + kx as isize - 2, w as isize);
                    sum += wx * row_sums[sx * cn + c];
                }
                dst_row[ox * cn + c] = (sum >> 8) as u8;
            }
        }
    }
    out
}

/// Builds a deterministic test image of `w x h` pixels across `P::CHANNEL_COUNT` channels.
fn patterned<P: Pixel<Subpixel = u8>>(w: u32, h: u32) -> ImageBuffer<P, Vec<u8>> {
    let len = w as usize * h as usize * usize::from(P::CHANNEL_COUNT);
    let data = (0..len)
        .map(|i| ((i.wrapping_mul(37).wrapping_add(i >> 3) ^ 0x5a) % 256) as u8)
        .collect();
    ImageBuffer::from_raw(w, h, data).expect("matching length")
}

/// Runs `pyr_down` on a patterned `w x h` image and checks dimensions, parallel size, and exact reference.
fn assert_parallel_pyr_down<P: Pixel<Subpixel = u8>>(w: u32, h: u32) {
    let img = patterned::<P>(w, h);
    let got = pyr_down(&img);
    assert_eq!(got.dimensions(), (w.div_ceil(2), h.div_ceil(2)));
    assert!(got.as_raw().len() >= (1 << 18));
    assert_eq!(got.as_raw(), &reference_pyr_down(&img));
}

#[test]
fn pyr_down_parallel_gray_matches_exact_reference() {
    assert_parallel_pyr_down::<image::Luma<u8>>(1024, 1024);
}

#[test]
fn pyr_down_parallel_rgb_odd_matches_exact_reference() {
    assert_parallel_pyr_down::<image::Rgb<u8>>(1025, 521);
}
