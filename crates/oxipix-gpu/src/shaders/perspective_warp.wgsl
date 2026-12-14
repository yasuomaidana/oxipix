struct TransformUniforms {
    src_width: u32,
    src_height: u32,
    dst_width: u32,
    dst_height: u32,
    // Inverse Homography Matrix H^-1 (row-major 3x3)
    m00: f32, m01: f32, m02: f32, _pad0: f32,
    m10: f32, m11: f32, m12: f32, _pad1: f32,
    m20: f32, m21: f32, m22: f32, _pad2: f32,
};

@group(0) @binding(0) var<storage, read> input_rgba: array<u32>;
@group(0) @binding(1) var<uniform> uniforms: TransformUniforms;
@group(0) @binding(2) var<storage, read_write> output_rgba: array<u32>;

fn sample_bilinear(u: f32, v: f32) -> u32 {
    if (u < 0.0 || u > f32(uniforms.src_width - 1u) || v < 0.0 || v > f32(uniforms.src_height - 1u)) {
        return 0xFFFFFFFFu; // White background for quiet zone
    }

    let x0 = min(u32(floor(u)), uniforms.src_width - 1u);
    let y0 = min(u32(floor(v)), uniforms.src_height - 1u);
    let x1 = min(x0 + 1u, uniforms.src_width - 1u);
    let y1 = min(y0 + 1u, uniforms.src_height - 1u);

    let fx = u - f32(x0);
    let fy = v - f32(y0);

    let p00 = input_rgba[y0 * uniforms.src_width + x0];
    let p10 = input_rgba[y0 * uniforms.src_width + x1];
    let p01 = input_rgba[y1 * uniforms.src_width + x0];
    let p11 = input_rgba[y1 * uniforms.src_width + x1];

    // Interpolate channels
    var out_val = 0u;
    for (var ch: u32 = 0u; ch < 4u; ch++) {
        let shift = ch * 8u;
        let c00 = f32((p00 >> shift) & 0xFFu);
        let c10 = f32((p10 >> shift) & 0xFFu);
        let c01 = f32((p01 >> shift) & 0xFFu);
        let c11 = f32((p11 >> shift) & 0xFFu);

        let top = mix(c00, c10, fx);
        let bot = mix(c01, c11, fx);
        let val = u32(clamp(mix(top, bot, fy), 0.0, 255.0));
        out_val |= (val << shift);
    }
    return out_val;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dx = id.x;
    let dy = id.y;

    if (dx >= uniforms.dst_width || dy >= uniforms.dst_height) {
        return;
    }

    let x = f32(dx);
    let y = f32(dy);

    // Apply inverse homography: (u, v, w) = H^-1 * (x, y, 1)
    let u_proj = uniforms.m00 * x + uniforms.m01 * y + uniforms.m02;
    let v_proj = uniforms.m10 * x + uniforms.m11 * y + uniforms.m12;
    let w_proj = uniforms.m20 * x + uniforms.m21 * y + uniforms.m22;

    var color = 0xFFFFFFFFu;
    if (abs(w_proj) > 0.00001) {
        let src_u = u_proj / w_proj;
        let src_v = v_proj / w_proj;
        color = sample_bilinear(src_u, src_v);
    }

    let out_idx = dy * uniforms.dst_width + dx;
    output_rgba[out_idx] = color;
}
