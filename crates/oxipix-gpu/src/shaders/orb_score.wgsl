// FAST 9-16 strength of every pixel of a packed grey level: the largest, over the dark and bright rings and all
// arcs of nine, of the smallest difference in the arc; zero where it does not exceed the threshold or within 3
// pixels of the border. Integers only, as the CPU computes it. One invocation writes one word: four pixels.

struct Scan {
    width: u32,
    height: u32,
    threshold: u32,
    unused: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> scan: Scan;
@group(0) @binding(2) var<storage, read_write> result: array<u32>;

fn pixel(x: i32, y: i32) -> i32 {
    let word = source[u32(y) * ((scan.width + 3u) / 4u) + u32(x) / 4u];
    return i32((word >> (8u * (u32(x) % 4u))) & 0xFFu);
}

fn arc(d: ptr<function, array<i32, 16>>) -> i32 {
    var best = 0;
    for (var start = 0u; start < 16u; start++) {
        var least = 255;
        for (var i = 0u; i < 9u; i++) {
            least = min(least, (*d)[(start + i) % 16u]);
        }
        best = max(best, least);
    }
    return best;
}

fn strength(x: i32, y: i32) -> u32 {
    if (x < 3 || y < 3 || x >= i32(scan.width) - 3 || y >= i32(scan.height) - 3) {
        return 0u;
    }
    var ring = array<vec2<i32>, 16>(
        vec2(0, 3), vec2(1, 3), vec2(2, 2), vec2(3, 1), vec2(3, 0), vec2(3, -1), vec2(2, -2), vec2(1, -3),
        vec2(0, -3), vec2(-1, -3), vec2(-2, -2), vec2(-3, -1), vec2(-3, 0), vec2(-3, 1), vec2(-2, 2), vec2(-1, 3));
    let p = pixel(x, y);
    var dark: array<i32, 16>;
    var bright: array<i32, 16>;
    for (var k = 0u; k < 16u; k++) {
        let c = pixel(x + ring[k].x, y + ring[k].y);
        dark[k] = max(p - c, 0);
        bright[k] = max(c - p, 0);
    }
    let best = u32(max(arc(&dark), arc(&bright)));
    return select(0u, best, best > scan.threshold);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let words = (scan.width + 3u) / 4u;
    if (id.x >= words || id.y >= scan.height) {
        return;
    }
    var out_word = 0u;
    for (var lane = 0u; lane < 4u; lane++) {
        out_word |= strength(i32(id.x * 4u + lane), i32(id.y)) << (8u * lane);
    }
    result[id.y * words + id.x] = out_word;
}
