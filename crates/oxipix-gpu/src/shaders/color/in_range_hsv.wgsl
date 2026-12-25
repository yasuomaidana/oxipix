// `in_range_hsv` of an RGBA picture into a packed grey mask. Integer arithmetic only, so it equals the CPU on every
// byte: WGSL's integer division truncates toward zero, as Rust's does. One invocation writes one word: four pixels.

struct Dims {
    width: u32,
    height: u32,
    range_count: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> dims: Dims;
// One per range: first hue, hues after it (wrapping through 0), smallest saturation, smallest value.
@group(0) @binding(2) var<storage, read> ranges: array<vec4<u32>>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

// Hue (0..=255 around the circle), saturation and value of an RGBA word.
fn hsv(word: u32) -> vec3<u32> {
    let r = i32(word & 0xFFu);
    let g = i32((word >> 8u) & 0xFFu);
    let b = i32((word >> 16u) & 0xFFu);
    let high = max(r, max(g, b));
    let spread = high - min(r, min(g, b));
    if (spread == 0) {
        return vec3<u32>(0u, 0u, u32(high));
    }
    var sector: i32;
    if (high == r) {
        sector = (g - b) * 256 / (6 * spread);
    } else if (high == g) {
        sector = (b - r) * 256 / (6 * spread) + 85;
    } else {
        sector = (r - g) * 256 / (6 * spread) + 170;
    }
    return vec3<u32>(u32(sector) & 0xFFu, u32(spread * 255 / high), u32(high));
}

fn mask(word: u32) -> u32 {
    let colour = hsv(word);
    for (var i = 0u; i < dims.range_count; i++) {
        let range = ranges[i];
        if (((colour.x - range.x) & 0xFFu) <= range.y && colour.y >= range.z && colour.z >= range.w) {
            return 0xFFu;
        }
    }
    return 0u;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let words = (dims.width + 3u) / 4u;
    if (id.x >= words || id.y >= dims.height) {
        return;
    }
    var out_word = 0u;
    for (var lane = 0u; lane < 4u; lane++) {
        let x = id.x * 4u + lane;
        if (x >= dims.width) {
            break;
        }
        out_word |= mask(source[id.y * dims.width + x]) << (8u * lane);
    }
    result[id.y * words + id.x] = out_word;
}
