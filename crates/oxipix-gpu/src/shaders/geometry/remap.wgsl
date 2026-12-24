// Bilinear remap of RGBA pictures, black outside the source: each destination pixel samples the position the map
// holds for it, with the sample of `bilinear.wgsl`. Equal to the CPU `remap` on every byte.

struct Remap {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> warp: Remap;
@group(0) @binding(2) var<storage, read> positions: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= warp.dst_width || id.y >= warp.dst_height) {
        return;
    }
    let at = id.y * warp.dst_width + id.x;
    result[at] = sample(positions[at].x, positions[at].y);
}
