// The difference `a - b` of two packed grey pictures, stopping at 0. One invocation writes one word, one byte lane
// per pixel.

struct Params {
    width: u32,
    height: u32,
    pad0: u32,
    pad1: u32,
};

@group(0) @binding(0) var<storage, read> a: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> b: array<u32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

fn lanes(word: u32) -> vec4<u32> {
    return (vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let words = (params.width + 3u) / 4u;
    if (id.x >= words || id.y >= params.height) {
        return;
    }
    let at = id.y * words + id.x;
    let minuend = lanes(a[at]);
    let d = minuend - min(minuend, lanes(b[at]));
    result[at] = d.x | (d.y << 8u) | (d.z << 16u) | (d.w << 24u);
}
