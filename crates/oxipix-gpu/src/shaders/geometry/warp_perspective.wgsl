// Bilinear perspective warp of RGBA pictures, black outside the source. Equal to the CPU `warp_perspective` on
// every byte: the same `f32` positions, the same fixed-point fractions (8 bits across, 12 down) and the same
// integer blend. WGSL division is only accurate to a few units in the last place, so the reciprocal of the
// denominator is computed here with integers, rounded as the CPU rounds it.

struct Warp {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    // Row-major 3x3 destination-to-source matrix.
    m0: f32, m1: f32, m2: f32, m3: f32,
    m4: f32, m5: f32, m6: f32, m7: f32,
    m8: f32,
    // Always zero; the compiler cannot know it, see `rounded`.
    zero: u32,
    pad0: u32,
    pad1: u32,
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

// `1 / value` rounded to the nearest `f32`, for a normal, finite `value`. Results too small to be normal are
// zero.
fn reciprocal(value: f32) -> f32 {
    let bits = bitcast<u32>(value) ^ warp.zero;
    let sign = bits & 0x80000000u;
    let exponent = (bits >> 23u) & 0xFFu;
    let fraction = bits & 0x7FFFFFu;
    if (fraction == 0u) {
        // A power of two: exact.
        if (exponent >= 254u) {
            return bitcast<f32>(sign);
        }
        return bitcast<f32>(sign | ((254u - exponent) << 23u));
    }
    if (exponent >= 253u) {
        return bitcast<f32>(sign);
    }
    // Long division of 2^47 by the 24-bit significand: a 24-bit quotient, then round on the remainder.
    let divisor = fraction | 0x800000u;
    var remainder = 0x800000u;
    var quotient = 0u;
    for (var i = 0u; i < 24u; i++) {
        remainder <<= 1u;
        quotient <<= 1u;
        if (remainder >= divisor) {
            remainder -= divisor;
            quotient |= 1u;
        }
    }
    if (remainder * 2u >= divisor) {
        quotient += 1u;
    }
    return bitcast<f32>(sign | ((253u - exponent) << 23u) | (quotient & 0x7FFFFFu));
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

fn pixel(x: f32, y: f32) -> u32 {
    let w = rounded(rounded(rounded(warp.m7 * y) + warp.m8) + rounded(warp.m6 * x));
    // A zero (or denormal) denominator has no source position.
    if ((bitcast<u32>(w) & 0x7F800000u) == 0u) {
        return 0u;
    }
    let inverse = reciprocal(w);
    let u = rounded(rounded(rounded(warp.m1 * y) + warp.m2) + rounded(warp.m0 * x));
    let v = rounded(rounded(rounded(warp.m4 * y) + warp.m5) + rounded(warp.m3 * x));
    return sample(rounded(u * inverse), rounded(v * inverse));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= warp.dst_width || id.y >= warp.dst_height) {
        return;
    }
    result[id.y * warp.dst_width + id.x] = pixel(f32(id.x), f32(id.y));
}
