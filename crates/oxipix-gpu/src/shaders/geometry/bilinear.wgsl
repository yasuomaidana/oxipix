// The fixed-point bilinear sample of the RGBA warps and remap, equal to the CPU kernel on every byte. The file it is
// joined to declares `source` and a uniform `warp` with the source and destination sizes.

// Nearest integer of a non-negative value, halves up (WGSL `round` takes halves to even).
fn nearest(value: f32) -> u32 {
    let below = floor(value);
    return u32(below) + select(0u, 1u, value - below >= 0.5);
}

fn sample(u: f32, v: f32) -> u32 {
    let inside = u >= 0.0 && v >= 0.0 && u <= f32(warp.src_width - 1u) && v <= f32(warp.src_height - 1u);
    if (!inside) {
        return 0u;
    }
    let right = select(0u, 1u, warp.src_width > 1u);
    let down = select(0u, 1u, warp.src_height > 1u);
    let xi = nearest(u * 256.0);
    let yi = nearest(v * 4096.0);
    let x0 = min(xi >> 8u, warp.src_width - 1u - right);
    let y0 = min(yi >> 12u, warp.src_height - 1u - down);
    let fx = xi - (x0 << 8u);
    let fy = yi - (y0 << 12u);
    let top = y0 * warp.src_width + x0;
    let bottom = top + down * warp.src_width;
    let p00 = source[top];
    let p10 = source[top + right];
    let p01 = source[bottom];
    let p11 = source[bottom + right];
    var blended = 0u;
    for (var shift = 0u; shift < 32u; shift += 8u) {
        let upper = ((p00 >> shift) & 0xFFu) * (256u - fx) + ((p10 >> shift) & 0xFFu) * fx;
        let lower = ((p01 >> shift) & 0xFFu) * (256u - fx) + ((p11 >> shift) & 0xFFu) * fx;
        let value = (upper * (4096u - fy) + lower * fy) >> 16u;
        blended |= ((value + 8u) >> 4u) << shift;
    }
    return blended;
}
