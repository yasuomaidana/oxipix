// Bilinear affine warp of RGBA pictures, black outside the source. Equal to the CPU `warp_affine` on every byte:
// the same `f32` positions, then the sample of `bilinear.wgsl`.

struct Warp {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    // Destination-to-source map [a, b, c, d, e, f].
    a: f32, b: f32, c: f32, d: f32,
    e: f32, f: f32,
    // Always zero; the compiler cannot know it, see `rounded`.
    zero: u32,
    pad: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> warp: Warp;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

// `value` as stored in 32 bits, so that a product is rounded before it is added: no fused multiply-add.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ warp.zero);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= warp.dst_width || id.y >= warp.dst_height) {
        return;
    }
    let x = f32(id.x);
    let y = f32(id.y);
    let row_u = rounded(rounded(warp.b * y) + warp.c);
    let row_v = rounded(rounded(warp.e * y) + warp.f);
    let u = row_u + rounded(warp.a * x);
    let v = row_v + rounded(warp.d * x);
    result[id.y * warp.dst_width + id.x] = sample(u, v);
}
