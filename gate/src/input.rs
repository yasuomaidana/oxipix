/// Noise, or for `fast_scene` flat rectangles over a gradient. `cv.cpp` builds the same bytes.
fn input(op: &str, w: usize, h: usize, c: usize) -> Vec<u8> {
    let noise = |i: usize| ((i as u64).wrapping_mul(2_654_435_761) >> 13) as u8;
    if op != "fast_scene" && op != "orb_scene" {
        return (0..w * h * c).map(noise).collect();
    }
    let mut data: Vec<u8> = (0..w * h).map(|i| 64 + (((i % w + 2 * (i / w)) >> 3) % 64) as u8).collect();
    for k in 0..400usize {
        let r = |j: usize| ((k * 7 + j) as u64).wrapping_mul(2_654_435_761) as usize >> 7;
        let (x0, y0) = (r(0) % w, r(1) % h);
        let (rw, rh, v) = (4 + r(2) % 37, 4 + r(3) % 37, (r(4) % 256) as u8);
        for y in y0..(y0 + rh).min(h) {
            data[y * w + x0..y * w + (x0 + rw).min(w)].fill(v);
        }
    }
    data
}
