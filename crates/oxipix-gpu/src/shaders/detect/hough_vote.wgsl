// The votes of the standard line transform for a packed grey edge picture: every non-zero pixel adds one to the
// cell of its rho in each of the 180 rows of the accumulator.
//
// The CPU computes `x * cos + y * sin`, rounds it to an `f32` and then to a whole number, halves to the even one. On arm64
// it does not round `x * cos` before. A shader promises neither, so both terms come from tables that the CPU built, as
// whole numbers of 64 bits with 44 of them after the point, and `nearest` does the two roundings.

struct Params {
    width: u32,
    height: u32,
    words: u32,
    rho_count: u32,
    threshold: u32,
    capacity: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
// `columns[x * 180 + n]` is `x * cos(n degrees)`; `rows[y * 180 + n]` is `y * sin(n degrees)`.
@group(0) @binding(2) var<storage, read> columns: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> rows: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read_write> accumulator: array<atomic<u32>>;

const ANGLES: u32 = 180u;

const HALF: u32 = 0x80000000u;

// The sum of two terms, low word first, as the nearest whole number.
fn nearest(a: vec2<u32>, b: vec2<u32>) -> i32 {
    var low = a.x + b.x;
    var high = a.y + b.y + u32(low < a.x);
    let negative = high >= HALF;
    if (negative) {
        low = ~low + 1u;
        high = ~high + u32(low == 0u);
    }
    let whole = high >> 12u;
    // The 32 bits after the point, and whether anything follows them.
    let part = (high << 20u) | (low >> 12u);
    let more = (low & 0xfffu) != 0u;
    // An `f32` of this size has 23 bits after its first one. What is at most half of its last bit away from a half
    // becomes that half.
    let reach = select(1u << (firstLeadingBit(whole) + 8u), 128u, whole == 0u);
    var up = part >= HALF;
    let apart = select(HALF - part, part - HALF, up);
    if (apart < reach || (apart == reach && !(up && more))) {
        up = (whole & 1u) == 1u;
    }
    let size = i32(whole + u32(up));
    return select(size, -size, negative);
}

// One invocation per word of four pixels.
@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    let word = source[id.y * params.words + id.x];
    if (word == 0u) {
        return;
    }
    let stride = params.rho_count + 2u;
    let origin = i32((params.rho_count - 1u) / 2u) + 1;
    for (var k = 0u; k < 4u; k++) {
        let x = id.x * 4u + k;
        if (x >= params.width || ((word >> (8u * k)) & 255u) == 0u) {
            continue;
        }
        for (var n = 0u; n < ANGLES; n++) {
            let rho = nearest(columns[x * ANGLES + n], rows[id.y * ANGLES + n]);
            atomicAdd(&accumulator[(n + 1u) * stride + u32(rho + origin)], 1u);
        }
    }
}
