struct Dimensions {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
};

struct Kernel {
    weights: array<vec4<f32>, 3>, // 3x3 packed as vec4s (first 3 components used)
};

@group(0) @binding(0) var<storage, read> input_rgba: array<u32>;
@group(0) @binding(1) var<uniform> kernel_weights: Kernel;
@group(0) @binding(2) var<uniform> dims: Dimensions;
@group(0) @binding(3) var<storage, read_write> output_rgba: array<u32>;

fn get_pixel(x: i32, y: i32) -> vec4<f32> {
    let cx = clamp(x, 0, i32(dims.width) - 1);
    let cy = clamp(y, 0, i32(dims.height) - 1);
    let idx = u32(cy) * dims.width + u32(cx);
    let packed_val = input_rgba[idx];

    let r = f32(packed_val & 0xFFu);
    let g = f32((packed_val >> 8u) & 0xFFu);
    let b = f32((packed_val >> 16u) & 0xFFu);
    let a = f32((packed_val >> 24u) & 0xFFu);
    return vec4<f32>(r, g, b, a);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = id.x;
    let y = id.y;

    if (x >= dims.width || y >= dims.height) {
        return;
    }

    var acc = vec3<f32>(0.0, 0.0, 0.0);

    for (var dy: i32 = -1; dy <= 1; dy++) {
        let row_weights = kernel_weights.weights[dy + 1];
        for (var dx: i32 = -1; dx <= 1; dx++) {
            let px = get_pixel(i32(x) + dx, i32(y) + dy);
            let w = row_weights[dx + 1];
            acc += px.rgb * w;
        }
    }

    let alpha = get_pixel(i32(x), i32(y)).a;
    let r_clamped = u32(clamp(acc.r, 0.0, 255.0));
    let g_clamped = u32(clamp(acc.g, 0.0, 255.0));
    let b_clamped = u32(clamp(acc.b, 0.0, 255.0));
    let a_clamped = u32(clamp(alpha, 0.0, 255.0));

    let out_idx = y * dims.width + x;
    output_rgba[out_idx] = r_clamped | (g_clamped << 8u) | (b_clamped << 16u) | (a_clamped << 24u);
}
