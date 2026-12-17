// alpha * x + beta on every byte of a packed picture. The CPU computes the result of all 256 values, so the shader
// only looks bytes up and equals the CPU on every byte. One invocation maps one word: four bytes, whether they are
// four grey pixels or one RGBA pixel.

struct Dims {
    words_per_row: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> dims: Dims;
@group(0) @binding(2) var<storage, read> table: array<u32, 256>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= dims.words_per_row || id.y >= dims.height) {
        return;
    }
    let at = id.y * dims.words_per_row + id.x;
    let word = source[at];
    result[at] = table[word & 0xFFu]
        | (table[(word >> 8u) & 0xFFu] << 8u)
        | (table[(word >> 16u) & 0xFFu] << 16u)
        | (table[word >> 24u] << 24u);
}
