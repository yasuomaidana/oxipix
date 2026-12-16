// Separable Gaussian blur of a packed grey or RGBA picture in one pass, with the integer arithmetic of the CPU:
// each pass rounds (sum + 128) >> 8 with weights that add up to 256, and edge pixels repeat.
// One invocation writes one word (four grey pixels or one RGBA pixel). A workgroup first filters the 16 words of
// its 16 rows and of the `radius` rows above and below into shared memory, then sums them vertically.

struct Params {
    width: u32,
    height: u32,
    words: u32,
    radius: u32,
    // 1 for a grey picture, 0 for RGBA.
    grey: vec4<u32>,
    // Weight `t` is weights[t / 4][t % 4].
    weights: array<vec4<u32>, 17>,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

// 16 columns by 16 + 2 * 32 rows: the largest radius is 32.
var<workgroup> across: array<u32, 1280>;

fn weight(t: u32) -> u32 {
    return params.weights[t / 4u][t % 4u];
}

fn unpack(word: u32) -> vec4<u32> {
    return (vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
}

fn pack(sum: vec4<u32>) -> u32 {
    let v = (sum >> vec4<u32>(8u)) << vec4<u32>(0u, 8u, 16u, 24u);
    return v.x | v.y | v.z | v.w;
}

fn grey_pixel(row: u32, x: u32) -> u32 {
    return (source[row + x / 4u] >> (8u * (x % 4u))) & 255u;
}

// The four bytes of word `column` shifted `offset` pixels along row `y`, clamped to the picture.
fn tap(column: u32, y: u32, offset: i32) -> vec4<u32> {
    let row = y * params.words;
    let last = i32(params.width) - 1;
    if (params.grey.x == 0u) {
        return unpack(source[row + u32(clamp(i32(column) + offset, 0, last))]);
    }
    let x = vec4<u32>(clamp(vec4<i32>(i32(column * 4u) + offset) + vec4<i32>(0, 1, 2, 3), vec4<i32>(0), vec4<i32>(last)));
    return vec4<u32>(grey_pixel(row, x.x), grey_pixel(row, x.y), grey_pixel(row, x.z), grey_pixel(row, x.w));
}

fn horizontal(column: u32, y: u32) -> u32 {
    var sum = vec4<u32>(128u);
    for (var t = 0u; t <= 2u * params.radius; t++) {
        sum += weight(t) * tap(column, y, i32(t) - i32(params.radius));
    }
    return pack(sum);
}

@compute @workgroup_size(16, 16)
fn main(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    let first_column = id.x - local.x;
    let first_row = i32(id.y - local.y) - i32(params.radius);
    let cells = 16u * (16u + 2u * params.radius);
    for (var i = index; i < cells; i += 256u) {
        let column = first_column + i % 16u;
        let y = u32(clamp(first_row + i32(i / 16u), 0, i32(params.height) - 1));
        if (column < params.words) {
            across[i] = horizontal(column, y);
        }
    }
    workgroupBarrier();
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    var sum = vec4<u32>(128u);
    for (var t = 0u; t <= 2u * params.radius; t++) {
        sum += weight(t) * unpack(across[(local.y + t) * 16u + local.x]);
    }
    result[id.y * params.words + id.x] = pack(sum);
}
