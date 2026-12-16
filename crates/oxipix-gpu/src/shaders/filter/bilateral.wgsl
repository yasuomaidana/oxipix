// The bilateral filter of a packed grey or RGBA picture, as the CPU: the taps of the disc in row order, each
// weighted by its distance and by a table indexed with the sum of absolute channel differences. The CPU computes
// both. One invocation writes one word: four grey pixels or one RGBA pixel.

struct Dims {
    width: u32,
    height: u32,
    channels: u32,
    taps: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> dims: Dims;
// Triples (dx, dy, spatial weight), the offsets as two's complement and the weight as the bits of an f32.
@group(0) @binding(2) var<storage, read> taps: array<u32>;
@group(0) @binding(3) var<storage, read> colour: array<f32>;
@group(0) @binding(4) var<storage, read_write> result: array<u32>;

fn clamped(at: u32, offset: u32, len: u32) -> u32 {
    return u32(clamp(i32(at) + bitcast<i32>(offset), 0, i32(len) - 1));
}

fn grey(x: u32, y: u32) -> u32 {
    let word = source[y * ((dims.width + 3u) / 4u) + x / 4u];
    return (word >> (8u * (x % 4u))) & 0xFFu;
}

fn filter_grey(x: u32, y: u32) -> u32 {
    let centre = i32(grey(x, y));
    var sum = 0.0;
    var total = 0.0;
    for (var t = 0u; t < dims.taps; t++) {
        let sx = clamped(x, taps[3u * t], dims.width);
        let sy = clamped(y, taps[3u * t + 1u], dims.height);
        let value = grey(sx, sy);
        let weight = bitcast<f32>(taps[3u * t + 2u]) * colour[u32(abs(i32(value) - centre))];
        total += weight;
        sum += weight * f32(value);
    }
    return u32(sum / total + 0.5);
}

fn channels_of(word: u32) -> vec4<u32> {
    return (vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(0xFFu);
}

fn filter_rgba(x: u32, y: u32) -> u32 {
    let centre = vec4<i32>(channels_of(source[y * dims.width + x]));
    var sum = vec4<f32>(0.0);
    var total = 0.0;
    for (var t = 0u; t < dims.taps; t++) {
        let sx = clamped(x, taps[3u * t], dims.width);
        let sy = clamped(y, taps[3u * t + 1u], dims.height);
        let value = channels_of(source[sy * dims.width + sx]);
        let apart = abs(vec4<i32>(value) - centre);
        let weight = bitcast<f32>(taps[3u * t + 2u]) * colour[u32(apart.x + apart.y + apart.z + apart.w)];
        total += weight;
        sum += weight * vec4<f32>(value);
    }
    let mean = vec4<u32>(sum / total + vec4<f32>(0.5));
    return mean.x | (mean.y << 8u) | (mean.z << 16u) | (mean.w << 24u);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var words = dims.width;
    if (dims.channels == 1u) {
        words = (dims.width + 3u) / 4u;
    }
    if (id.x >= words || id.y >= dims.height) {
        return;
    }
    var word = 0u;
    if (dims.channels == 1u) {
        for (var lane = 0u; lane < 4u; lane++) {
            let x = id.x * 4u + lane;
            if (x >= dims.width) {
                break;
            }
            word |= filter_grey(x, id.y) << (8u * lane);
        }
    } else {
        word = filter_rgba(id.x, id.y);
    }
    result[id.y * words + id.x] = word;
}
