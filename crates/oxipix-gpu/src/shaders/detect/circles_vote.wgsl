// The votes of the circle transform for a packed grey edge picture: every edge pixel adds one to the cell at each
// radius along its gradient line, in both directions. The gradient is the 3x3 Sobel response of the smoothed
// picture (edges clamped), normalised, as on the CPU.
//
// Cells are rounded half away from zero as on the CPU; WGSL's `round` rounds half to even, so `nearest` does it
// itself: `trunc` and the difference to it are exact.

struct Params {
    width: u32,
    height: u32,
    words: u32,
    min_radius: u32,
    max_radius: u32,
    votes: u32,
    capacity: u32,
    groups: u32,
};

@group(0) @binding(0) var<storage, read> edges: array<u32>;
@group(0) @binding(1) var<storage, read> blurred: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> accumulator: array<atomic<u32>>;

fn pixel(x: i32, y: i32) -> i32 {
    let at = vec2<u32>(clamp(vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(i32(params.width), i32(params.height)) - 1));
    return i32((blurred[at.y * params.words + at.x / 4u] >> (8u * (at.x % 4u))) & 255u);
}

fn gradient(x: i32, y: i32) -> vec2<i32> {
    let a = pixel(x - 1, y - 1);
    let b = pixel(x, y - 1);
    let c = pixel(x + 1, y - 1);
    let d = pixel(x - 1, y);
    let f = pixel(x + 1, y);
    let g = pixel(x - 1, y + 1);
    let h = pixel(x, y + 1);
    let k = pixel(x + 1, y + 1);
    return vec2<i32>(c - a + 2 * (f - d) + k - g, g - a + 2 * (h - b) + k - c);
}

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
    let word = edges[id.y * params.words + id.x];
    if (word == 0u) {
        return;
    }
    for (var k = 0u; k < 4u; k++) {
        let x = id.x * 4u + k;
        if (x >= params.width || ((word >> (8u * k)) & 255u) == 0u) {
            continue;
        }
        let g = vec2<f32>(gradient(i32(x), i32(id.y)));
        let direction = g / max(sqrt(g.x * g.x + g.y * g.y), 1e-30);
        for (var s = 0u; s < 2u; s++) {
            let way = 1.0 - 2.0 * f32(s);
            for (var r = params.min_radius; r <= params.max_radius; r++) {
                let reach = way * f32(r);
                let cx = nearest(f32(x) + reach * direction.x);
                let cy = nearest(f32(id.y) + reach * direction.y);
                if (cx >= 0 && cy >= 0 && u32(cx) < params.width && u32(cy) < params.height) {
                    atomicAdd(&accumulator[u32(cy) * params.width + u32(cx)], 1u);
                }
            }
        }
    }
}
