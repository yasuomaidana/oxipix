// INTER_LINEAR_EXACT of a packed grey picture. The CPU computes the taps in f64 (WGSL has none); the shader only
// does integer arithmetic, so it equals the CPU on every byte. One invocation writes one word: four pixels.

struct Dims {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> dims: Dims;
// Triples (first, second, weight of the second out of 256): one per destination column, then one per row.
@group(0) @binding(2) var<storage, read> taps: array<u32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

fn pixel(x: u32, y: u32) -> u32 {
    let word = source[y * ((dims.src_width + 3u) / 4u) + x / 4u];
    return (word >> (8u * (x % 4u))) & 0xFFu;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let words = (dims.dst_width + 3u) / 4u;
    if (id.x >= words || id.y >= dims.dst_height) {
        return;
    }
    let row = 3u * (dims.dst_width + id.y);
    let y0 = taps[row];
    let y1 = taps[row + 1u];
    let wy = taps[row + 2u];
    var out_word = 0u;
    for (var lane = 0u; lane < 4u; lane++) {
        let x = id.x * 4u + lane;
        if (x >= dims.dst_width) {
            break;
        }
        let x0 = taps[3u * x];
        let x1 = taps[3u * x + 1u];
        let wx = taps[3u * x + 2u];
        let top = pixel(x0, y0) * (256u - wx) + pixel(x1, y0) * wx;
        let bottom = pixel(x0, y1) * (256u - wx) + pixel(x1, y1) * wx;
        out_word |= ((top * (256u - wy) + bottom * wy + 32768u) >> 16u) << (8u * lane);
    }
    result[id.y * words + id.x] = out_word;
}
