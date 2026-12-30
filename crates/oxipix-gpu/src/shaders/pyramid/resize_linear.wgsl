// `cv::resize(..., INTER_LINEAR)` of OpenCV's generic code (`ResizeCompat::Portable`) on a packed grey or RGBA
// picture: 11-bit weights, the horizontal blend `(left * w0 + right * w1) >> 4` of the two source rows, then the
// vertical `(((b0 * top) >> 16) + ((b1 * bottom) >> 16) + 2) >> 2`. The CPU computes the taps (f32 positions);
// everything here is integer, so the result equals the CPU byte for byte.
// One invocation writes one word of the result: one RGBA pixel, or four grey pixels.

struct Params {
    width: u32,
    height: u32,
    out_width: u32,
    out_height: u32,
    src_words: u32,
    out_words: u32,
    grey: u32,
    _pad: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
// Triples (index, weight of the left source, weight of the right one, of 2048): one per destination column, then
// one per row. An index is clamped to the picture here for rows (it may be -1) and already is for columns.
@group(0) @binding(2) var<storage, read> taps: array<u32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

fn pixel(x: u32, y: u32, c: u32) -> u32 {
    if (params.grey == 1u) {
        let at = y * params.src_words * 4u + x;
        return (source[at / 4u] >> (8u * (at % 4u))) & 255u;
    }
    return (source[y * params.src_words + x] >> (8u * c)) & 255u;
}

// The horizontally blended source row `y` at destination column `x`.
fn across(x: u32, y: u32, c: u32) -> u32 {
    let left = taps[3u * x];
    let right = min(left + 1u, params.width - 1u);
    return (pixel(left, y, c) * taps[3u * x + 1u] + pixel(right, y, c) * taps[3u * x + 2u]) >> 4u;
}

fn blended(x: u32, y: u32, c: u32) -> u32 {
    let row = 3u * (params.out_width + y);
    let first = clamp(i32(taps[row]), 0, i32(params.height) - 1);
    let second = clamp(i32(taps[row]) + 1, 0, i32(params.height) - 1);
    let top = (taps[row + 1u] * across(x, u32(first), c)) >> 16u;
    let bottom = (taps[row + 2u] * across(x, u32(second), c)) >> 16u;
    return min((top + bottom + 2u) >> 2u, 255u);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.out_words || id.y >= params.out_height) {
        return;
    }
    var word = 0u;
    if (params.grey == 1u) {
        for (var k = 0u; k < 4u; k++) {
            let x = id.x * 4u + k;
            if (x < params.out_width) {
                word |= blended(x, id.y, 0u) << (8u * k);
            }
        }
    } else {
        for (var c = 0u; c < 4u; c++) {
            word |= blended(id.x, id.y, c) << (8u * c);
        }
    }
    result[id.y * params.out_words + id.x] = word;
}
