// The rotated BRIEF bits of the keypoints of one level. The CPU turns the pattern; this samples the level,
// smoothed by the 7x7 float Gaussian at each point, and compares.
//
// The CPU's rounding must be reproduced bit for bit, and a backend may fuse or reorder float operations. Every
// term of the filter is positive, so any way of evaluating it lands within 0.001 of the true sum: a float result
// that is not that close to a half rounds to the right byte. The rest is computed again in exact integers.

struct Level {
    width: u32,
    height: u32,
    fused: u32,
    always_exact: u32,
    // The bits of the taps, from the outer to the middle one.
    taps: vec4<u32>,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> level: Level;
@group(0) @binding(2) var<storage, read> centres: array<vec2<i32>>;
// 512 per keypoint: x in the low and y in the high 16 bits.
@group(0) @binding(3) var<storage, read> offsets: array<u32>;
@group(0) @binding(4) var<storage, read_write> result: array<u32>;

fn mirror(i: i32, n: i32) -> i32 {
    if (n == 1) {
        return 0;
    }
    let period = 2 * n - 2;
    var m = i % period;
    if (m < 0) {
        m += period;
    }
    return select(m, period - m, m >= n);
}

fn pixel(x: i32, y: i32) -> u32 {
    let column = u32(mirror(x, i32(level.width)));
    let row = u32(mirror(y, i32(level.height)));
    let word = source[row * ((level.width + 3u) / 4u) + column / 4u];
    return (word >> (8u * (column % 4u))) & 0xFFu;
}

fn tap(i: u32) -> u32 {
    return level.taps[min(i, 6u - i)];
}

fn step_float(k: f32, v: f32, sum: f32) -> f32 {
    if (level.fused != 0u) {
        return fma(k, v, sum);
    }
    return k * v + sum;
}

// Exact arithmetic on non-negative numbers below 512, as 64-bit fixed point with 54 fraction bits: the low word
// in x, the high word in y.

fn add64(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let low = a.x + b.x;
    return vec2(low, a.y + b.y + select(0u, 1u, low < a.x));
}

fn shl64(v: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) {
        return v;
    }
    if (n >= 32u) {
        return vec2(0u, v.x << (n - 32u));
    }
    return vec2(v.x << n, (v.y << n) | (v.x >> (32u - n)));
}

fn shr64(v: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) {
        return v;
    }
    if (n >= 32u) {
        return vec2(v.y >> (n - 32u), 0u);
    }
    return vec2((v.x >> n) | (v.y << (32u - n)), v.y >> n);
}

fn greater64(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y > b.y || (a.y == b.y && a.x > b.x);
}

fn top_bit(v: vec2<u32>) -> u32 {
    if (v.y != 0u) {
        return 32u + firstLeadingBit(v.y);
    }
    return firstLeadingBit(v.x);
}

// Rounds to the 24 significant bits of an f32, ties to even.
fn round24(v: vec2<u32>) -> vec2<u32> {
    if (v.x == 0u && v.y == 0u) {
        return v;
    }
    let p = top_bit(v);
    if (p < 24u) {
        return v;
    }
    let s = p - 23u;
    var q = shr64(v, s);
    let kept = shl64(q, s);
    let rest = vec2(v.x - kept.x, v.y - kept.y - select(0u, 1u, v.x < kept.x));
    let half = shl64(vec2(1u, 0u), s - 1u);
    if (greater64(rest, half) || (all(rest == half) && (q.x & 1u) == 1u)) {
        q = add64(q, vec2(1u, 0u));
    }
    return shl64(q, s);
}

fn mul32(a: u32, b: u32) -> vec2<u32> {
    let al = a & 0xFFFFu;
    let ah = a >> 16u;
    let bl = b & 0xFFFFu;
    let bh = b >> 16u;
    let middle = add64(shl64(vec2(al * bh, 0u), 16u), shl64(vec2(ah * bl, 0u), 16u));
    return add64(vec2(al * bl, ah * bh), middle);
}

// The exact product of the f32 with the bits `k` and the value `v`, which has at most 24 significant bits.
fn product(k: u32, v: vec2<u32>) -> vec2<u32> {
    if (v.x == 0u && v.y == 0u) {
        return v;
    }
    let p = top_bit(v);
    let s = select(0u, p - 23u, p > 23u);
    let whole = mul32((k & 0x7FFFFFu) | 0x800000u, shr64(v, s).x);
    let shift = i32(k >> 23u) - 150 + i32(s);
    if (shift >= 0) {
        return shl64(whole, u32(shift));
    }
    return shr64(whole, u32(-shift));
}

fn step_exact(k: u32, v: vec2<u32>, sum: vec2<u32>) -> vec2<u32> {
    var term = product(k, v);
    if (level.fused == 0u) {
        term = round24(term);
    }
    return round24(add64(term, sum));
}

fn whole(v: u32) -> vec2<u32> {
    return vec2(0u, v << 22u);
}

fn blurred_exact(x: i32, y: i32) -> u32 {
    var rows: array<vec2<u32>, 7>;
    for (var r = 0u; r < 7u; r++) {
        let v = y + i32(r) - 3;
        var sum = round24(product(tap(0u), whole(pixel(x - 3, v))));
        for (var i = 1u; i < 7u; i++) {
            sum = step_exact(tap(i), whole(pixel(x + i32(i) - 3, v)), sum);
        }
        rows[r] = sum;
    }
    var sum = round24(product(level.taps[3], rows[3]));
    for (var j = 1u; j < 4u; j++) {
        sum = step_exact(level.taps[3u - j], round24(add64(rows[3u + j], rows[3u - j])), sum);
    }
    var q = sum.y >> 22u;
    let rest = vec2(sum.x, sum.y & 0x3FFFFFu);
    let half = vec2(0u, 0x200000u);
    if (greater64(rest, half) || (all(rest == half) && (q & 1u) == 1u)) {
        q += 1u;
    }
    return min(q, 255u);
}

fn blurred(x: i32, y: i32) -> u32 {
    if (level.always_exact != 0u) {
        return blurred_exact(x, y);
    }
    var rows: array<f32, 7>;
    for (var r = 0u; r < 7u; r++) {
        let v = y + i32(r) - 3;
        var sum = bitcast<f32>(tap(0u)) * f32(pixel(x - 3, v));
        for (var i = 1u; i < 7u; i++) {
            sum = step_float(bitcast<f32>(tap(i)), f32(pixel(x + i32(i) - 3, v)), sum);
        }
        rows[r] = sum;
    }
    var sum = bitcast<f32>(level.taps[3]) * rows[3];
    for (var j = 1u; j < 4u; j++) {
        sum = step_float(bitcast<f32>(level.taps[3u - j]), rows[3u + j] + rows[3u - j], sum);
    }
    if (abs(fract(sum) - 0.5) < 0.001) {
        return blurred_exact(x, y);
    }
    return u32(clamp(round(sum), 0.0, 255.0));
}

// The smoothed pixel: blurred inside the level, and outside it the mirrored level, unblurred as in OpenCV.
fn sample(at: vec2<i32>) -> u32 {
    if (at.x >= 0 && at.y >= 0 && at.x < i32(level.width) && at.y < i32(level.height)) {
        return blurred(at.x, at.y);
    }
    return pixel(at.x, at.y);
}

fn point(keypoint: u32, i: u32) -> vec2<i32> {
    let packed = bitcast<i32>(offsets[keypoint * 512u + i]);
    return centres[keypoint] + vec2((packed << 16u) >> 16u, packed >> 16u);
}

// One invocation per keypoint and word of its descriptor: 32 pairs.
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let keypoint = id.y;
    if (id.x >= 8u || keypoint >= arrayLength(&centres)) {
        return;
    }
    var bits = 0u;
    for (var bit = 0u; bit < 32u; bit++) {
        let pair = id.x * 32u + bit;
        if (sample(point(keypoint, 2u * pair)) < sample(point(keypoint, 2u * pair + 1u))) {
            bits |= 1u << bit;
        }
    }
    result[keypoint * 8u + id.x] = bits;
}
