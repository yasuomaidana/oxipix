// Erosion of a packed grey picture by a (2 rx + 1) x (2 ry + 1) window; pixels outside the picture do not take
// part. Dilation is the same pass with `flip` all ones: the maximum is the inverted minimum of the inverted picture.
// One invocation writes one word: the four windows are folded together, one byte lane each.

struct Params {
    width: u32,
    height: u32,
    rx: u32,
    ry: u32,
    flip: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

// Word `i` of row `y`, with every byte outside the picture set to 255, which never wins.
fn word_at(i: i32, y: u32) -> u32 {
    let words = (params.width + 3u) / 4u;
    if (i < 0 || u32(i) >= words) {
        return 0xFFFFFFFFu;
    }
    var word = source[y * words + u32(i)] ^ params.flip;
    let inside = params.width - 4u * u32(i);
    if (inside < 4u) {
        word |= 0xFFFFFFFFu << (8u * inside);
    }
    return word;
}

fn lanes(word: u32) -> vec4<u32> {
    return (vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let words = (params.width + 3u) / 4u;
    if (id.x >= words || id.y >= params.height) {
        return;
    }
    // The first pixel of the leftmost window.
    let left = i32(id.x * 4u) - i32(params.rx);
    let last = min(id.y + params.ry, params.height - 1u);
    var acc = vec4<u32>(255u);
    for (var y = id.y - min(id.y, params.ry); y <= last; y++) {
        var word = left >> 2u;
        var byte = u32(left - word * 4);
        var low = word_at(word, y);
        var high = word_at(word + 1, y);
        for (var tap = 0u; tap <= 2u * params.rx; tap++) {
            // The four pixels that start `byte` bytes into `low`.
            var four = low;
            if (byte != 0u) {
                four = (low >> (8u * byte)) | (high << (32u - 8u * byte));
            }
            acc = min(acc, lanes(four));
            byte++;
            if (byte == 4u) {
                byte = 0u;
                word++;
                low = high;
                high = word_at(word + 1, y);
            }
        }
    }
    let packed = acc.x | (acc.y << 8u) | (acc.z << 16u) | (acc.w << 24u);
    result[id.y * words + id.x] = packed ^ params.flip;
}
