// The votes of the standard line transform for a packed grey edge picture: every non-zero pixel adds one to the
// cell of its rho in each of the 180 rows of the accumulator.
//
// The CPU computes `x * cos + y * sin` in `f32` and rounds half away from zero. A shader compiler may fuse a
// multiply with the add and so round differently, therefore the two products come from tables that the CPU built,
// and only their sum is taken here. WGSL's `round` rounds half to even, so `nearest` does it itself: `trunc` and
// the difference to it are exact.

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
@group(0) @binding(2) var<storage, read> columns: array<f32>;
@group(0) @binding(3) var<storage, read> rows: array<f32>;
@group(0) @binding(4) var<storage, read_write> accumulator: array<atomic<u32>>;

const ANGLES: u32 = 180u;

fn nearest(s: f32) -> i32 {
    let t = trunc(s);
    if (abs(s - t) >= 0.5) {
        return i32(t) + i32(sign(s));
    }
    return i32(t);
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
            let rho = nearest(columns[x * ANGLES + n] + rows[id.y * ANGLES + n]);
            atomicAdd(&accumulator[(n + 1u) * stride + u32(rho + origin)], 1u);
        }
    }
}
