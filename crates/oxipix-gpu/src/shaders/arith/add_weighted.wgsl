// alpha * x + beta * y + gamma on every byte of two packed pictures of the same shape. The CPU computes the result of
// all 65536 pairs, so the shader only looks them up and equals the CPU on every byte. One invocation maps one word of
// each picture: four bytes, whether they are four grey pixels or one RGBA pixel.

struct Dims {
    words_per_row: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> dims: Dims;
// One byte per pair: the result of (x, y) is byte 256 * x + y.
@group(0) @binding(2) var<storage, read> table: array<u32, 16384>;
@group(0) @binding(3) var<storage, read> other: array<u32>;
@group(0) @binding(4) var<storage, read_write> result: array<u32>;

fn lookup(x: u32, y: u32) -> u32 {
    let at = (x << 8u) | y;
    return (table[at >> 2u] >> (8u * (at & 3u))) & 0xFFu;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= dims.words_per_row || id.y >= dims.height) {
        return;
    }
    let at = id.y * dims.words_per_row + id.x;
    let a = source[at];
    let b = other[at];
    result[at] = lookup(a & 0xFFu, b & 0xFFu)
        | (lookup((a >> 8u) & 0xFFu, (b >> 8u) & 0xFFu) << 8u)
        | (lookup((a >> 16u) & 0xFFu, (b >> 16u) & 0xFFu) << 16u)
        | (lookup(a >> 24u, b >> 24u) << 24u);
}
