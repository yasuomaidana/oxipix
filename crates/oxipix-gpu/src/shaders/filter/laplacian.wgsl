// The 4-neighbour Laplacian of a packed grey picture with repeated edge pixels, written as
// min(|response| * 255 / strongest, 255). `strongest` holds 255 for the plain magnitude; for a normalized
// picture it holds 1 and `measure` raises it to the largest magnitude before `main` reads it.
// One invocation handles one word: four pixels.

struct Params {
    width: u32,
    height: u32,
    words: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> strongest: atomic<u32>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

fn unpack(word: u32) -> vec4<i32> {
    return vec4<i32>((vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u));
}

// |response| of the four pixels of word `id`; lanes past the last column are 0.
fn magnitudes(id: vec2<u32>) -> vec4<u32> {
    let row = id.y * params.words;
    let up = (max(id.y, 1u) - 1u) * params.words;
    let down = min(id.y + 1u, params.height - 1u) * params.words;
    let centre = unpack(source[row + id.x]);
    var left = vec4<i32>(centre.x, centre.xyz);
    if (id.x > 0u) {
        left.x = unpack(source[row + id.x - 1u]).w;
    }
    var right = vec4<i32>(centre.yzw, centre.w);
    if (id.x + 1u < params.words) {
        right.w = unpack(source[row + id.x + 1u]).x;
    }
    let columns = vec4<u32>(id.x * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
    // The last column of the picture is its own right neighbour; the bytes after it are unspecified.
    right = select(right, centre, columns >= vec4<u32>(params.width - 1u));
    let ring = unpack(source[up + id.x]) + unpack(source[down + id.x]) + left + right;
    return select(vec4<u32>(0u), vec4<u32>(abs(ring - 4 * centre)), columns < vec4<u32>(params.width));
}

@compute @workgroup_size(16, 16)
fn measure(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    let m = magnitudes(id.xy);
    atomicMax(&strongest, max(max(m.x, m.y), max(m.z, m.w)));
    // Overwritten by `main`; the two entry points share one bind group layout.
    result[id.y * params.words + id.x] = 0u;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    let divisor = atomicLoad(&strongest);
    let v = min(magnitudes(id.xy) * 255u / vec4<u32>(divisor), vec4<u32>(255u)) << vec4<u32>(0u, 8u, 16u, 24u);
    result[id.y * params.words + id.x] = v.x | v.y | v.z | v.w;
}
