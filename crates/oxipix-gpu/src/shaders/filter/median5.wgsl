// Median of a 5x5 window, per channel, with repeated edge pixels. Four bytes are one `vec4`: the channels
// of one pixel of an RGBA picture, or four neighbouring pixels of a packed grey one. Every column of the window is
// sorted, then the network of the CPU kernel (`median_networks.rs`) places the median.

struct Dims {
    width: u32,
    height: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> dims: Dims;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

// An RGBA buffer holds a word per pixel; a packed grey one is shorter (equal only when one pixel wide, where
// both readings give the same first byte).
fn is_rgba() -> bool {
    return arrayLength(&source) == dims.width * dims.height;
}

// The bytes of word `x` of row `y`, shifted by `dx` pixels.
fn lanes(x: u32, dx: i32, y: u32) -> vec4<f32> {
    let last = i32(dims.width) - 1;
    if (is_rgba()) {
        return unpack4x8unorm(source[y * dims.width + u32(clamp(i32(x) + dx, 0, last))]);
    }
    let row = y * ((dims.width + 3u) / 4u);
    var word = 0u;
    for (var lane = 0u; lane < 4u; lane++) {
        let p = u32(clamp(i32(4u * x + lane) + dx, 0, last));
        word |= ((source[row + p / 4u] >> (8u * (p % 4u))) & 0xFFu) << (8u * lane);
    }
    return unpack4x8unorm(word);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var words = dims.width;
    if (!is_rgba()) {
        words = (dims.width + 3u) / 4u;
    }
    if (id.x >= words || id.y >= dims.height) {
        return;
    }
    let row0 = u32(clamp(i32(id.y) + -2, 0, i32(dims.height) - 1));
    let row1 = u32(clamp(i32(id.y) + -1, 0, i32(dims.height) - 1));
    let row2 = u32(clamp(i32(id.y) + 0, 0, i32(dims.height) - 1));
    let row3 = u32(clamp(i32(id.y) + 1, 0, i32(dims.height) - 1));
    let row4 = u32(clamp(i32(id.y) + 2, 0, i32(dims.height) - 1));
    var t: vec4<f32>;
    var c0r0 = lanes(id.x, -2, row0);
    var c0r1 = lanes(id.x, -2, row1);
    var c0r2 = lanes(id.x, -2, row2);
    var c0r3 = lanes(id.x, -2, row3);
    var c0r4 = lanes(id.x, -2, row4);
    var c1r0 = lanes(id.x, -1, row0);
    var c1r1 = lanes(id.x, -1, row1);
    var c1r2 = lanes(id.x, -1, row2);
    var c1r3 = lanes(id.x, -1, row3);
    var c1r4 = lanes(id.x, -1, row4);
    var c2r0 = lanes(id.x, 0, row0);
    var c2r1 = lanes(id.x, 0, row1);
    var c2r2 = lanes(id.x, 0, row2);
    var c2r3 = lanes(id.x, 0, row3);
    var c2r4 = lanes(id.x, 0, row4);
    var c3r0 = lanes(id.x, 1, row0);
    var c3r1 = lanes(id.x, 1, row1);
    var c3r2 = lanes(id.x, 1, row2);
    var c3r3 = lanes(id.x, 1, row3);
    var c3r4 = lanes(id.x, 1, row4);
    var c4r0 = lanes(id.x, 2, row0);
    var c4r1 = lanes(id.x, 2, row1);
    var c4r2 = lanes(id.x, 2, row2);
    var c4r3 = lanes(id.x, 2, row3);
    var c4r4 = lanes(id.x, 2, row4);
    t = c0r0; c0r0 = min(t, c0r1); c0r1 = max(t, c0r1);
    t = c0r3; c0r3 = min(t, c0r4); c0r4 = max(t, c0r4);
    t = c0r2; c0r2 = min(t, c0r4); c0r4 = max(t, c0r4);
    t = c0r2; c0r2 = min(t, c0r3); c0r3 = max(t, c0r3);
    t = c0r1; c0r1 = min(t, c0r4); c0r4 = max(t, c0r4);
    t = c0r0; c0r0 = min(t, c0r3); c0r3 = max(t, c0r3);
    t = c0r0; c0r0 = min(t, c0r2); c0r2 = max(t, c0r2);
    t = c0r1; c0r1 = min(t, c0r3); c0r3 = max(t, c0r3);
    t = c0r1; c0r1 = min(t, c0r2); c0r2 = max(t, c0r2);
    t = c1r0; c1r0 = min(t, c1r1); c1r1 = max(t, c1r1);
    t = c1r3; c1r3 = min(t, c1r4); c1r4 = max(t, c1r4);
    t = c1r2; c1r2 = min(t, c1r4); c1r4 = max(t, c1r4);
    t = c1r2; c1r2 = min(t, c1r3); c1r3 = max(t, c1r3);
    t = c1r1; c1r1 = min(t, c1r4); c1r4 = max(t, c1r4);
    t = c1r0; c1r0 = min(t, c1r3); c1r3 = max(t, c1r3);
    t = c1r0; c1r0 = min(t, c1r2); c1r2 = max(t, c1r2);
    t = c1r1; c1r1 = min(t, c1r3); c1r3 = max(t, c1r3);
    t = c1r1; c1r1 = min(t, c1r2); c1r2 = max(t, c1r2);
    t = c2r0; c2r0 = min(t, c2r1); c2r1 = max(t, c2r1);
    t = c2r3; c2r3 = min(t, c2r4); c2r4 = max(t, c2r4);
    t = c2r2; c2r2 = min(t, c2r4); c2r4 = max(t, c2r4);
    t = c2r2; c2r2 = min(t, c2r3); c2r3 = max(t, c2r3);
    t = c2r1; c2r1 = min(t, c2r4); c2r4 = max(t, c2r4);
    t = c2r0; c2r0 = min(t, c2r3); c2r3 = max(t, c2r3);
    t = c2r0; c2r0 = min(t, c2r2); c2r2 = max(t, c2r2);
    t = c2r1; c2r1 = min(t, c2r3); c2r3 = max(t, c2r3);
    t = c2r1; c2r1 = min(t, c2r2); c2r2 = max(t, c2r2);
    t = c3r0; c3r0 = min(t, c3r1); c3r1 = max(t, c3r1);
    t = c3r3; c3r3 = min(t, c3r4); c3r4 = max(t, c3r4);
    t = c3r2; c3r2 = min(t, c3r4); c3r4 = max(t, c3r4);
    t = c3r2; c3r2 = min(t, c3r3); c3r3 = max(t, c3r3);
    t = c3r1; c3r1 = min(t, c3r4); c3r4 = max(t, c3r4);
    t = c3r0; c3r0 = min(t, c3r3); c3r3 = max(t, c3r3);
    t = c3r0; c3r0 = min(t, c3r2); c3r2 = max(t, c3r2);
    t = c3r1; c3r1 = min(t, c3r3); c3r3 = max(t, c3r3);
    t = c3r1; c3r1 = min(t, c3r2); c3r2 = max(t, c3r2);
    t = c4r0; c4r0 = min(t, c4r1); c4r1 = max(t, c4r1);
    t = c4r3; c4r3 = min(t, c4r4); c4r4 = max(t, c4r4);
    t = c4r2; c4r2 = min(t, c4r4); c4r4 = max(t, c4r4);
    t = c4r2; c4r2 = min(t, c4r3); c4r3 = max(t, c4r3);
    t = c4r1; c4r1 = min(t, c4r4); c4r4 = max(t, c4r4);
    t = c4r0; c4r0 = min(t, c4r3); c4r3 = max(t, c4r3);
    t = c4r0; c4r0 = min(t, c4r2); c4r2 = max(t, c4r2);
    t = c4r1; c4r1 = min(t, c4r3); c4r3 = max(t, c4r3);
    t = c4r1; c4r1 = min(t, c4r2); c4r2 = max(t, c4r2);
    t = c1r4; c1r4 = min(t, c4r3); c4r3 = max(t, c4r3);
    t = c3r1; c3r1 = min(t, c4r0); c4r0 = max(t, c4r0);
    t = c1r2; c1r2 = min(t, c4r1); c4r1 = max(t, c4r1);
    t = c1r4; c1r4 = min(t, c2r1); c2r1 = max(t, c2r1);
    t = c0r1; c0r1 = min(t, c2r2); c2r2 = max(t, c2r2);
    t = c2r4; c2r4 = min(t, c3r0); c3r0 = max(t, c3r0);
    t = c1r3; c1r3 = min(t, c4r2); c4r2 = max(t, c4r2);
    t = c0r3; c0r3 = min(t, c2r1); c2r1 = max(t, c2r1);
    t = c2r3; c2r3 = min(t, c4r2); c4r2 = max(t, c4r2);
    t = c4r4; c4r4 = min(t, c3r4); c3r4 = max(t, c3r4);
    t = c3r3; c3r3 = min(t, c4r1); c4r1 = max(t, c4r1);
    t = c2r2; c2r2 = min(t, c2r4); c2r4 = max(t, c2r4);
    t = c0r4; c0r4 = min(t, c1r0); c1r0 = max(t, c1r0);
    t = c0r4; c2r2 = max(t, c2r2);
    t = c0r0; c0r0 = min(t, c2r2); c2r2 = max(t, c2r2);
    t = c3r3; c3r3 = min(t, c1r3); c1r3 = max(t, c1r3);
    t = c0r2; c0r2 = min(t, c2r3); c2r3 = max(t, c2r3);
    t = c1r3; c1r3 = min(t, c2r0); c2r0 = max(t, c2r0);
    t = c2r4; c2r4 = min(t, c4r3);
    t = c1r4; c0r0 = max(t, c0r0);
    t = c3r2; c3r2 = min(t, c1r1); c1r1 = max(t, c1r1);
    t = c0r0; c3r1 = max(t, c3r1);
    t = c0r1; c1r2 = max(t, c1r2);
    t = c4r1; c4r1 = min(t, c4r2);
    t = c2r3; c2r3 = min(t, c4r1);
    t = c2r3; c2r3 = min(t, c4r4); c4r4 = max(t, c4r4);
    t = c2r0; c2r0 = min(t, c2r4); c2r4 = max(t, c2r4);
    t = c3r4; c3r4 = min(t, c3r0);
    t = c2r0; c2r0 = min(t, c2r2); c2r2 = max(t, c2r2);
    t = c0r3; c0r3 = min(t, c2r0); c2r0 = max(t, c2r0);
    t = c0r3; c1r3 = max(t, c1r3);
    t = c1r0; c1r0 = min(t, c4r4);
    t = c1r0; c1r0 = min(t, c1r2); c1r2 = max(t, c1r2);
    t = c1r0; c1r0 = min(t, c3r1); c3r1 = max(t, c3r1);
    t = c3r3; c3r3 = min(t, c4r0); c4r0 = max(t, c4r0);
    t = c3r1; c3r1 = min(t, c3r2); c3r2 = max(t, c3r2);
    t = c2r2; c2r2 = min(t, c4r0); c4r0 = max(t, c4r0);
    t = c1r2; c1r2 = min(t, c4r0);
    t = c1r1; c1r1 = min(t, c2r0); c2r0 = max(t, c2r0);
    t = c0r2; c0r2 = min(t, c2r2); c2r2 = max(t, c2r2);
    t = c2r4; c2r4 = min(t, c3r4);
    t = c1r3; c3r3 = max(t, c3r3);
    t = c1r1; c1r1 = min(t, c2r3); c2r3 = max(t, c2r3);
    t = c2r0; c2r0 = min(t, c2r4);
    t = c0r2; c1r0 = max(t, c1r0);
    t = c2r0; c2r0 = min(t, c3r3); c3r3 = max(t, c3r3);
    t = c2r1; c2r1 = min(t, c3r3);
    t = c2r2; c2r2 = min(t, c3r2); c3r2 = max(t, c3r2);
    t = c2r1; c2r1 = min(t, c2r3); c2r3 = max(t, c2r3);
    t = c1r2; c1r2 = min(t, c2r1); c2r1 = max(t, c2r1);
    t = c3r2; c3r2 = min(t, c2r3);
    t = c2r0; c1r0 = max(t, c1r0);
    t = c1r2; c2r2 = max(t, c2r2);
    t = c1r0; c3r1 = max(t, c3r1);
    t = c1r1; c3r1 = max(t, c3r1);
    t = c2r1; c2r1 = min(t, c3r2);
    t = c2r1; c2r1 = min(t, c3r1); c3r1 = max(t, c3r1);
    t = c2r1; c2r2 = max(t, c2r2);
    t = c2r2; c2r2 = min(t, c3r1);
    result[id.y * words + id.x] = pack4x8unorm(c2r2);
}
