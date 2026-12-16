// First pass of the exact Euclidean distance transform: for every pixel of a packed grey mask, the distance to
// the nearest zero pixel of its column, as `f32` bits (1e20 when the column has none). One invocation per column.

struct Params {
    width: u32,
    height: u32,
    mask_words: u32, // words in one row of the packed mask
    nothing_bits: u32,
}

@group(0) @binding(0) var<storage, read> mask: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> distances: array<u32>;

const FAR: f32 = 1e20;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x + 16u * id.y;
    if (x >= params.width) {
        return;
    }
    var d = FAR;
    for (var y = 0u; y < params.height; y++) {
        let word = mask[y * params.mask_words + x / 4u];
        d = select(d + 1.0, 0.0, ((word >> (8u * (x % 4u))) & 0xffu) == 0u);
        distances[y * params.width + x] = bitcast<u32>(d);
    }
    d = FAR;
    for (var y = params.height; y > 0u; y--) {
        let at = (y - 1u) * params.width + x;
        d = min(d + 1.0, bitcast<f32>(distances[at]));
        distances[at] = bitcast<u32>(d);
    }
}
