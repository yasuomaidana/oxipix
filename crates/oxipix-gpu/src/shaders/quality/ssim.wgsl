// Structural similarity of two packed grey pictures. Each invocation takes one column of 11x11 windows and
// `BLOCK` rows of it, keeps the last eleven horizontally blurred rows in private memory and writes the sum of
// its windows. Pixels are centred on 128, which leaves variances and covariances as they are and keeps the
// products small enough for f32.

const BLOCK: u32 = 64u;

struct Params {
    // Windows in a row and in a column, words in a row of a picture, zero.
    size: vec4<u32>,
    // The eleven weights of the Gaussian; the last component is unused.
    weights: array<vec4<f32>, 3>,
}

@group(0) @binding(0) var<storage, read> first_picture: array<u32>;
@group(0) @binding(1) var<storage, read> second_picture: array<u32>;
@group(0) @binding(2) var<uniform> params: Params;
@group(0) @binding(3) var<storage, read_write> sums: array<f32>;

// The blurred (x, y) and (x*x, y*y, x*y) of the last eleven rows. The squares and the cross term share a vector so
// that a device rounds them alike, and a picture against itself cancels.
var<private> means: array<vec2<f32>, 11>;
var<private> products: array<vec3<f32>, 11>;

fn weight(t: u32) -> f32 {
    return params.weights[t / 4u][t % 4u];
}

// Fills `means` and `products` for row `y` from column `x` on.
fn blur_across(x: u32, y: u32) {
    let row = y * params.size.z;
    var mean = vec2<f32>(0.0);
    var product = vec3<f32>(0.0);
    for (var t = 0u; t < 11u; t++) {
        let at = x + t;
        let shift = 8u * (at % 4u);
        let p = f32((first_picture[row + at / 4u] >> shift) & 255u) - 128.0;
        let q = f32((second_picture[row + at / 4u] >> shift) & 255u) - 128.0;
        mean += weight(t) * vec2<f32>(p, q);
        product += weight(t) * vec3<f32>(p * p, q * q, p * q);
    }
    means[y % 11u] = mean;
    products[y % 11u] = product;
}

// The similarity of the window whose first row is `top`.
fn similarity(top: u32) -> f32 {
    var mean = vec2<f32>(0.0);
    var product = vec3<f32>(0.0);
    for (var t = 0u; t < 11u; t++) {
        let slot = (top + t) % 11u;
        mean += weight(t) * means[slot];
        product += weight(t) * products[slot];
    }
    let c1 = 6.5025;
    let c2 = 58.5225;
    let ma = mean.x + 128.0;
    let mb = mean.y + 128.0;
    // Variances and covariance, hidden from the optimiser behind a xor with zero: a backend that reassociates
    // them with the constant loses the cancellation of a picture against itself.
    let spread = product - mean.xyx * mean.xyy;
    let kept = bitcast<vec3<f32>>(bitcast<vec3<u32>>(spread) ^ vec3<u32>(params.size.w));
    return (2.0 * ma * mb + c1) * (2.0 * kept.z + c2) / ((ma * ma + mb * mb + c1) * (kept.x + kept.y + c2));
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let inner = params.size.x;
    let rows = params.size.y;
    let start = id.y * BLOCK;
    if id.x >= inner || start >= rows {
        return;
    }
    let end = min(start + BLOCK, rows);
    for (var y = start; y < start + 10u; y++) {
        blur_across(id.x, y);
    }
    var total = 0.0;
    for (var top = start; top < end; top++) {
        blur_across(id.x, top + 10u);
        total += similarity(top);
    }
    sums[id.y * inner + id.x] = total;
}
