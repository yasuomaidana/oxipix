// Canny edges of a packed grey picture, equal to the CPU on every byte. Four passes over the same bindings:
//
//   classify: Sobel, magnitude and non-maximum suppression. `edges` holds one byte per pixel (0, 1 weak,
//             255 strong) and `parent` makes every candidate a set of its own.
//   link:     unites each candidate with its candidate neighbours (lock-free union-find: a parent only ever
//             gets smaller, so every loop ends and the result does not depend on the order).
//   mark:     flattens the sets and marks the root of every set that holds a strong pixel.
//   emit:     a candidate is an edge (255) if its root is marked. This is the hysteresis, without iterating on the
//             CPU and without a readback.
//
// Magnitudes are compared squared, in integers: the CPU compares their `f32` square roots, which are strictly
// increasing over the values an 8-bit picture can give, and the thresholds are converted to squares to match.

struct Params {
    width: u32,
    height: u32,
    words: u32,
    low: u32,
    high: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> parent: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> edges: array<u32>;

const MARK: u32 = 0x80000000u;
const STRONG: u32 = 255u;
// The magnitudes around the 64 x 16 pixels of a workgroup.
const COLUMNS: u32 = 66u;
const CELLS: u32 = 1188u;

var<workgroup> magnitudes: array<u32, CELLS>;

fn pixel(x: i32, y: i32) -> i32 {
    let at = vec2<u32>(clamp(vec2<i32>(x, y), vec2<i32>(0), vec2<i32>(i32(params.width), i32(params.height)) - 1));
    return i32((source[at.y * params.words + at.x / 4u] >> (8u * (at.x % 4u))) & 255u);
}

fn gradient(x: i32, y: i32) -> vec2<i32> {
    let a = pixel(x - 1, y - 1);
    let b = pixel(x, y - 1);
    let c = pixel(x + 1, y - 1);
    let d = pixel(x - 1, y);
    let f = pixel(x + 1, y);
    let g = pixel(x - 1, y + 1);
    let h = pixel(x, y + 1);
    let k = pixel(x + 1, y + 1);
    return vec2<i32>(c - a + 2 * (f - d) + k - g, g - a + 2 * (h - b) + k - c);
}

// The class of the pixel in cell `cell` of the workgroup's magnitudes: the strongest along its gradient, or not.
fn suppress(x: u32, y: u32, cell: u32) -> u32 {
    let m = magnitudes[cell];
    if (x == 0u || y == 0u || x + 1u >= params.width || y + 1u >= params.height || m < params.low) {
        return 0u;
    }
    let d = gradient(i32(x), i32(y));
    let size = vec2<u32>(abs(d));
    let steep = size.y << 15u;
    // The step to the later of the two neighbours to compare with.
    var step = COLUMNS - 1u;
    if ((d.x < 0) == (d.y < 0)) {
        step = COLUMNS + 1u;
    }
    if (steep > size.x * 79109u) {
        step = COLUMNS;
    }
    if (steep < size.x * 13573u) {
        step = 1u;
    }
    if (m < magnitudes[cell - step] || m <= magnitudes[cell + step]) {
        return 0u;
    }
    return select(1u, STRONG, m >= params.high);
}

@compute @workgroup_size(16, 16)
fn classify(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) index: u32,
) {
    let first = vec2<i32>(i32((id.x - local.x) * 4u), i32(id.y - local.y)) - 1;
    for (var i = index; i < CELLS; i += 256u) {
        let d = gradient(first.x + i32(i % COLUMNS), first.y + i32(i / COLUMNS));
        magnitudes[i] = u32(d.x * d.x + d.y * d.y);
    }
    workgroupBarrier();
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    var word = 0u;
    for (var k = 0u; k < 4u; k++) {
        let x = id.x * 4u + k;
        if (x < params.width) {
            let class_ = suppress(x, id.y, (local.y + 1u) * COLUMNS + local.x * 4u + k + 1u);
            let i = id.y * params.width + x;
            atomicStore(&parent[i], select(0u, i, class_ != 0u));
            word |= class_ << (8u * k);
        }
    }
    edges[id.y * params.words + id.x] = word;
}

fn class_of(x: u32, y: u32) -> u32 {
    return (edges[y * params.words + x / 4u] >> (8u * (x % 4u))) & 255u;
}

fn parent_of(i: u32) -> u32 {
    return atomicLoad(&parent[i]) & ~MARK;
}

fn root(start: u32) -> u32 {
    var i = start;
    loop {
        let up = parent_of(i);
        if (up == i) {
            break;
        }
        i = up;
    }
    return i;
}

// Joins the sets of two candidates: the larger root goes under the smaller one.
fn unite(first: u32, second: u32) {
    var a = first;
    var b = second;
    loop {
        a = root(a);
        b = root(b);
        if (a == b) {
            return;
        }
        let low = min(a, b);
        let high = max(a, b);
        let before = atomicMin(&parent[high], low);
        if (before == high) {
            return;
        }
        // Someone else moved `high` meanwhile: what was above it still has to be joined with `low`.
        a = before;
        b = low;
    }
}

@compute @workgroup_size(16, 16)
fn link(@builtin(global_invocation_id) id: vec3<u32>) {
    _ = &source;
    // Candidates are never on the border, so their neighbours are inside the picture.
    if (id.x >= params.width || id.y >= params.height || class_of(id.x, id.y) == 0u) {
        return;
    }
    let i = id.y * params.width + id.x;
    // The neighbours before this pixel; the others unite with it from their side.
    if (class_of(id.x - 1u, id.y) != 0u) {
        unite(i, i - 1u);
    }
    for (var dx = 0u; dx < 3u; dx++) {
        if (class_of(id.x + dx - 1u, id.y - 1u) != 0u) {
            unite(i, i - params.width + dx - 1u);
        }
    }
}

@compute @workgroup_size(16, 16)
fn mark(@builtin(global_invocation_id) id: vec3<u32>) {
    _ = &source;
    if (id.x >= params.width || id.y >= params.height) {
        return;
    }
    let class_ = class_of(id.x, id.y);
    if (class_ == 0u) {
        return;
    }
    let i = id.y * params.width + id.x;
    let top = root(i);
    if (top != i) {
        atomicStore(&parent[i], top);
    }
    if (class_ == STRONG) {
        atomicOr(&parent[top], MARK);
    }
}

@compute @workgroup_size(16, 16)
fn emit(@builtin(global_invocation_id) id: vec3<u32>) {
    _ = &source;
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    var word = 0u;
    for (var k = 0u; k < 4u; k++) {
        let x = id.x * 4u + k;
        if (x < params.width && class_of(x, id.y) != 0u) {
            let top = parent_of(id.y * params.width + x);
            if ((atomicLoad(&parent[top]) & MARK) != 0u) {
                word |= STRONG << (8u * k);
            }
        }
    }
    edges[id.y * params.words + id.x] = word;
}
