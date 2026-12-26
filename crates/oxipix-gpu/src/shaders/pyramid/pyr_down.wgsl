// `pyrDown` of a packed grey or RGBA picture: the 1-4-6-4-1 binomial kernel in both directions at every second
// row and column, mirrored edges without repeating the edge pixel (BORDER_REFLECT_101), (sum + 128) >> 8. The sum
// of the 5 x 5 weights is 256 and every term is an integer, so it equals the CPU byte for byte.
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
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

fn weight(t: i32) -> u32 {
    // 1 4 6 4 1 for t = 0..4
    let d = abs(t - 2);
    return select(select(1u, 4u, d == 1), 6u, d == 0);
}

fn mirror(i: i32, n: i32) -> i32 {
    if (n == 1) {
        return 0;
    }
    var j = i;
    // Offsets are at most two, so two foldings are enough, even for a side of two.
    for (var k = 0; k < 2; k++) {
        if (j < 0) {
            j = -j;
        }
        if (j >= n) {
            j = 2 * (n - 1) - j;
        }
    }
    return j;
}

fn pixel(x: i32, y: i32, c: u32) -> u32 {
    if (params.grey == 1u) {
        let at = u32(y) * params.src_words * 4u + u32(x);
        return (source[at / 4u] >> (8u * (at % 4u))) & 255u;
    }
    return (source[u32(y) * params.src_words + u32(x)] >> (8u * c)) & 255u;
}

fn filtered(x: u32, y: u32, c: u32) -> u32 {
    var sum = 128u;
    for (var j = 0; j < 5; j++) {
        let row = mirror(2 * i32(y) + j - 2, i32(params.height));
        var across = 0u;
        for (var i = 0; i < 5; i++) {
            across += weight(i) * pixel(mirror(2 * i32(x) + i - 2, i32(params.width)), row, c);
        }
        sum += weight(j) * across;
    }
    return sum >> 8u;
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
                word |= filtered(x, id.y, 0u) << (8u * k);
            }
        }
    } else {
        for (var c = 0u; c < 4u; c++) {
            word |= filtered(id.x, id.y, c) << (8u * c);
        }
    }
    result[id.y * params.out_words + id.x] = word;
}
