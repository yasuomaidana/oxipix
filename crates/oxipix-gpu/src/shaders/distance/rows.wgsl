// Second pass of the exact Euclidean distance transform: the lower envelope of the parabolas
// (x - v)^2 + g[v]^2 along each row of column distances `g`, in integers. One invocation per row.
//
// The envelope's stack lives in the destination row, one word per parabola: the apex column `v` in the low half
// and the first column where it is the lowest in the high half. The row is written from right to left, and the
// k-th parabola starts at column k or later, so a result never overwrites a parabola that is still needed.

struct Params {
    width: u32,
    height: u32,
    mask_words: u32,
    nothing_bits: u32, // the result for a mask without a zero pixel, as `f32` bits
}

@group(0) @binding(0) var<storage, read> columns: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> distances: array<u32>;

fn column(at: u32) -> f32 {
    return bitcast<f32>(columns[at]);
}

fn squared(at: u32) -> u32 {
    let g = u32(column(at));
    return g * g;
}

// (x - v)^2 + s; the difference may wrap, its square does not.
fn parabola(x: u32, v: u32, s: u32) -> u32 {
    let d = x - v;
    return d * d + s;
}

// `x` rounded to the nearest number with 24 significant bits, ties to even, as `f32(x)` rounds on the CPU.
fn to_24_bits(x: u32) -> u32 {
    if (x < 0x1000000u) {
        return x;
    }
    let extra = 8u - countLeadingZeros(x);
    let half = 1u << (extra - 1u);
    let odd = (x >> extra) & 1u;
    return ((x + half - 1u + odd) >> extra) << extra;
}

// The 64-bit square of `a < 2^26`, as (high, low).
fn square64(a: u32) -> vec2<u32> {
    let high = a >> 16u;
    let low = a & 0xffffu;
    let mid = 2u * high * low;
    let bottom = low * low;
    let sum = bottom + (mid << 16u);
    return vec2<u32>(high * high + (mid >> 16u) + u32(sum < bottom), sum);
}

// `x << s` as (high, low), for 0 < s < 64.
fn shift64(x: u32, s: u32) -> vec2<u32> {
    if (s < 32u) {
        return vec2<u32>(x >> (32u - s), x << s);
    }
    return vec2<u32>(x << (s - 32u), 0u);
}

fn exceeds(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.x > b.x || (a.x == b.x && a.y > b.y);
}

// The correctly rounded square root of `n`, as `f32` bits. The device's `sqrt` may be a few units off, so the
// result is moved until `n` lies between the squares of the midpoints to its two neighbours.
fn exact_sqrt(n: u32) -> u32 {
    let x = to_24_bits(n);
    if (x == 0u) {
        return 0u;
    }
    var bits = bitcast<u32>(sqrt(f32(x)));
    for (var i = 0; i < 4; i++) {
        let m = (bits & 0x7fffffu) | 0x800000u;
        // The root is m * 2^e.
        let e = i32(bits >> 23u) - 150;
        let s = u32(2 - 2 * e);
        if (exceeds(shift64(x, s), square64(2u * m + 1u))) {
            bits += 1u;
            continue;
        }
        // Below a power of two the neighbours are twice as close.
        let edge = u32(m == 0x800000u);
        let lower = (2u << edge) * m - 1u;
        if (exceeds(square64(lower), shift64(x, s + 2u * edge))) {
            bits -= 1u;
            continue;
        }
        break;
    }
    return bits;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let y = id.x + 16u * id.y;
    if (y >= params.height) {
        return;
    }
    let width = params.width;
    let base = y * width;
    var count = 0u;
    for (var q = 0u; q < width; q++) {
        if (!(column(base + q) < 1e19)) {
            continue;
        }
        let s = squared(base + q);
        var first = 0u;
        while (count > 0u) {
            let top = distances[base + count - 1u];
            let v = top & 0xffffu;
            let start = top >> 16u;
            let t = squared(base + v);
            if (parabola(start, q, s) >= parabola(start, v, t)) {
                first = (q * q - v * v + s - t) / (2u * (q - v)) + 1u;
                break;
            }
            count--;
        }
        if (first < width) {
            distances[base + count] = q | (first << 16u);
            count++;
        }
    }
    if (count == 0u) {
        for (var x = 0u; x < width; x++) {
            distances[base + x] = params.nothing_bits;
        }
        return;
    }
    var k = count - 1u;
    var top = distances[base + k];
    for (var x = width; x > 0u; x--) {
        let at = x - 1u;
        while (at < (top >> 16u)) {
            k--;
            top = distances[base + k];
        }
        let v = top & 0xffffu;
        distances[base + at] = exact_sqrt(parabola(at, v, squared(base + v)));
    }
}
