// Non-maximum suppression of the FAST strengths, and for every corner that stays and is far enough from the
// border the integer sums ORB needs: Harris over 7x7 and the moments of the disc of the patch. The CPU does all
// the floating point work with them.

struct Level {
    width: u32,
    height: u32,
    border: u32,
    radius: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<storage, read> strengths: array<u32>;
@group(0) @binding(2) var<uniform> level: Level;
// The half width of each row 0..=radius of the disc.
@group(0) @binding(3) var<storage, read> half_widths: array<u32>;
// Eight words a corner: x, y, score, the sums a, b, c and the moments m01, m10.
@group(0) @binding(4) var<storage, read_write> records: array<u32>;
@group(0) @binding(5) var<storage, read_write> found: atomic<u32>;

fn mirror(i: i32, n: i32) -> i32 {
    if (n == 1) {
        return 0;
    }
    let period = 2 * n - 2;
    var m = i % period;
    if (m < 0) {
        m += period;
    }
    return select(m, period - m, m >= n);
}

fn pixel(x: i32, y: i32) -> i32 {
    let column = u32(mirror(x, i32(level.width)));
    let row = u32(mirror(y, i32(level.height)));
    let word = source[row * ((level.width + 3u) / 4u) + column / 4u];
    return i32((word >> (8u * (column % 4u))) & 0xFFu);
}

fn strength(x: i32, y: i32) -> u32 {
    if (x < 0 || y < 0 || x >= i32(level.width) || y >= i32(level.height)) {
        return 0u;
    }
    let word = strengths[u32(y) * ((level.width + 3u) / 4u) + u32(x) / 4u];
    return (word >> (8u * (u32(x) % 4u))) & 0xFFu;
}

fn harris(x: i32, y: i32) -> vec3<i32> {
    var sums = vec3<i32>(0);
    for (var dy = -3; dy <= 3; dy++) {
        for (var dx = -3; dx <= 3; dx++) {
            let u = x + dx;
            let v = y + dy;
            let ix = 2 * (pixel(u + 1, v) - pixel(u - 1, v)) + (pixel(u + 1, v - 1) - pixel(u - 1, v - 1))
                + (pixel(u + 1, v + 1) - pixel(u - 1, v + 1));
            let iy = 2 * (pixel(u, v + 1) - pixel(u, v - 1)) + (pixel(u - 1, v + 1) - pixel(u - 1, v - 1))
                + (pixel(u + 1, v + 1) - pixel(u + 1, v - 1));
            sums += vec3(ix * ix, iy * iy, ix * iy);
        }
    }
    return sums;
}

fn moments(x: i32, y: i32) -> vec2<i32> {
    var m = vec2<i32>(0);
    let radius = i32(level.radius);
    for (var v = -radius; v <= radius; v++) {
        let half = i32(half_widths[abs(v)]);
        for (var u = -half; u <= half; u++) {
            let value = pixel(x + u, y + v);
            m += vec2(v * value, u * value);
        }
    }
    return m;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let x = i32(id.x);
    let y = i32(id.y);
    let s = strength(x, y);
    // Strength 1 is score 0, which never exceeds a neighbour's score.
    if (s <= 1u) {
        return;
    }
    let above = max(max(strength(x - 1, y - 1), strength(x, y - 1)), strength(x + 1, y - 1));
    let below = max(max(strength(x - 1, y + 1), strength(x, y + 1)), strength(x + 1, y + 1));
    let beside = max(strength(x - 1, y), strength(x + 1, y));
    if (s <= max(max(above, below), beside)) {
        return;
    }
    if (id.x < level.border || id.y < level.border || id.x + level.border >= level.width
        || id.y + level.border >= level.height) {
        return;
    }
    // Corners are never neighbours, so the buffer, sized for every other pixel each way, holds them all.
    let at = 8u * atomicAdd(&found, 1u);
    let sums = harris(x, y);
    let m = moments(x, y);
    records[at] = id.x;
    records[at + 1u] = id.y;
    records[at + 2u] = s - 1u;
    records[at + 3u] = bitcast<u32>(sums.x);
    records[at + 4u] = bitcast<u32>(sums.y);
    records[at + 5u] = bitcast<u32>(sums.z);
    records[at + 6u] = bitcast<u32>(m.x);
    records[at + 7u] = bitcast<u32>(m.y);
}
