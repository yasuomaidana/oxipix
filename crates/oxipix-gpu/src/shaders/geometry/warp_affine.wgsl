// Bilinear affine warp of RGBA pictures, black outside the source. Equal to the CPU `warp_affine` on every byte:
// the same `f32` positions, the same fixed-point fractions (8 bits across, 12 down) and the same integer blend.

struct Warp {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    // Destination-to-source map [a, b, c, d, e, f].
    a: f32, b: f32, c: f32, d: f32,
    e: f32, f: f32,
    // Always zero; the compiler cannot know it, see `rounded`.
    zero: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> warp: Warp;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

// `value` as stored in 32 bits, so that a product is rounded before it is added: no fused multiply-add.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ warp.zero);
}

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

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= warp.dst_width || id.y >= warp.dst_height) {
        return;
    }
    let x = f32(id.x);
    let y = f32(id.y);
    let row_u = rounded(rounded(warp.b * y) + warp.c);
    let row_v = rounded(rounded(warp.e * y) + warp.f);
    let u = row_u + rounded(warp.a * x);
    let v = row_v + rounded(warp.d * x);
    result[id.y * warp.dst_width + id.x] = sample(u, v);
}
