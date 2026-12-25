// Correlation of a packed grey or RGBA picture with a small kernel of integer weights, with the integer arithmetic of
// the CPU `IntegerKernel`: sum = max(0, weights . pixels), byte = min(255, (sum * multiplier + (1 << (shift - 1))) >>
// shift), negative weights being two's complement (the sum is modulo 2^32 and read as signed), and edge pixels repeat. One invocation writes one word (four grey pixels or one RGBA pixel).

struct Params {
    width: u32,
    height: u32,
    words: u32,
    radius: u32,
    // x: 1 for a grey picture, 0 for RGBA; y: multiplier; z: shift.
    mode: vec4<u32>,
    // Weight `t` of the row-major kernel is weights[t / 4][t % 4]; at most 7 x 7 of them.
    weights: array<vec4<u32>, 13>,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

fn weight(t: u32) -> u32 {
    return params.weights[t / 4u][t % 4u];
}

fn unpack(word: u32) -> vec4<u32> {
    return (vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
}

fn grey_pixel(row: u32, x: u32) -> u32 {
    return (source[row + x / 4u] >> (8u * (x % 4u))) & 255u;
}

// The four bytes of word `column` shifted `offset` pixels along row `y`, clamped to the picture.
fn tap(column: u32, y: u32, offset: i32) -> vec4<u32> {
    let row = y * params.words;
    let last = i32(params.width) - 1;
    if (params.mode.x == 0u) {
        return unpack(source[row + u32(clamp(i32(column) + offset, 0, last))]);
    }
    let x = vec4<u32>(clamp(vec4<i32>(i32(column * 4u) + offset) + vec4<i32>(0, 1, 2, 3), vec4<i32>(0), vec4<i32>(last)));
    return vec4<u32>(grey_pixel(row, x.x), grey_pixel(row, x.y), grey_pixel(row, x.z), grey_pixel(row, x.w));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    let side = 2u * params.radius + 1u;
    var sum = vec4<u32>(0u);
    for (var j = 0u; j < side; j++) {
        let y = u32(clamp(i32(id.y) + i32(j) - i32(params.radius), 0, i32(params.height) - 1));
        for (var i = 0u; i < side; i++) {
            let w = weight(j * side + i);
            if (w != 0u) {
                sum += w * tap(id.x, y, i32(i) - i32(params.radius));
            }
        }
    }
    let half = 1u << (params.mode.z - 1u);
    let positive = bitcast<vec4<u32>>(max(bitcast<vec4<i32>>(sum), vec4<i32>(0)));
    let v = min((positive * vec4<u32>(params.mode.y) + vec4<u32>(half)) >> vec4<u32>(params.mode.z), vec4<u32>(255u))
        << vec4<u32>(0u, 8u, 16u, 24u);
    result[id.y * params.words + id.x] = v.x | v.y | v.z | v.w;
}
