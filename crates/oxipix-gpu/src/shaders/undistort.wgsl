struct Params {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
    fx: f32, fy: f32, cx: f32, cy: f32,
    k1: f32, k2: f32, p1: f32, p2: f32,
    k3: f32, _pad2: f32, _pad3: f32, _pad4: f32,
};

@group(0) @binding(0) var<storage, read> input_rgba: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> output_rgba: array<u32>;

fn sample_bilinear(u: f32, v: f32) -> u32 {
    if (!(u >= 0.0 && v >= 0.0 && u <= f32(params.width - 1u) && v <= f32(params.height - 1u))) {
        return 0u;
    }
    let x0 = min(u32(floor(u)), params.width - 1u);
    let y0 = min(u32(floor(v)), params.height - 1u);
    let x1 = min(x0 + 1u, params.width - 1u);
    let y1 = min(y0 + 1u, params.height - 1u);
    let fx = u - f32(x0);
    let fy = v - f32(y0);
    let p00 = input_rgba[y0 * params.width + x0];
    let p10 = input_rgba[y0 * params.width + x1];
    let p01 = input_rgba[y1 * params.width + x0];
    let p11 = input_rgba[y1 * params.width + x1];
    var out_val = 0u;
    for (var ch: u32 = 0u; ch < 4u; ch++) {
        let shift = ch * 8u;
        let top = mix(f32((p00 >> shift) & 0xFFu), f32((p10 >> shift) & 0xFFu), fx);
        let bottom = mix(f32((p01 >> shift) & 0xFFu), f32((p11 >> shift) & 0xFFu), fx);
        out_val |= u32(clamp(mix(top, bottom, fy) + 0.5, 0.0, 255.0)) << shift;
    }
    return out_val;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }
    let x = (f32(id.x) - params.cx) / params.fx;
    let y = (f32(id.y) - params.cy) / params.fy;
    let xx = x * x;
    let yy = y * y;
    let xy = x * y;
    let r2 = xx + yy;
    let radial = 1.0 + r2 * (params.k1 + r2 * (params.k2 + r2 * params.k3));
    let xd = x * radial + 2.0 * params.p1 * xy + params.p2 * (r2 + 2.0 * xx);
    let yd = y * radial + params.p1 * (r2 + 2.0 * yy) + 2.0 * params.p2 * xy;
    output_rgba[id.y * params.width + id.x] =
        sample_bilinear(xd * params.fx + params.cx, yd * params.fy + params.cy);
}
