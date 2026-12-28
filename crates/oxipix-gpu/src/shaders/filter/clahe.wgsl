// CLAHE of a packed grey picture, equal to the CPU on every byte. Three passes over the same bindings, after the
// host has zeroed `hist`:
//
//   count:  one invocation per four pixels of the picture padded to a multiple of the grid (by reflection) adds
//           them to the histogram of their tile.
//   tables: one invocation per tile clips its histogram, spreads the excess and replaces each count by the table
//           entry of its level.
//   apply:  blends the entries of the four nearest tiles for every pixel.
//
// Nothing that decides a byte is left to the device's rounding. A table entry is the number of `thresholds` its
// cumulative count reaches, which the host finds with the CPU's own `f32` expression. The blend weights are the
// CPU's `f32`s, and every product and sum is rounded before the next one (see `rounded`).

struct Params {
    width: u32,
    height: u32,
    words: u32,
    // Pixels a bin may hold; 0 leaves the histograms as they are.
    limit: u32,
    // Tiles across and down, and the pixels of a tile across and down.
    tx: u32,
    ty: u32,
    tw: u32,
    th: u32,
    // Always zero; the compiler cannot know it, see `rounded`.
    zero: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
// 255 thresholds, then three words for each column and for each row: the number of tile centres at or before it,
// and the bits of the weights of the tiles before and after it.
@group(0) @binding(2) var<storage, read> host: array<u32>;
// 256 counters for each tile, row-major, later its table.
@group(0) @binding(3) var<storage, read_write> hist: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> result: array<u32>;

const COLUMNS: u32 = 255u;

// Every entry point reads every binding, so that the pipelines share one layout; `words` is never 0.
fn keep_bindings() {
    if (params.words == 0u) {
        result[0] = source[0] + host[0] + atomicLoad(&hist[0]);
    }
}

// Index `i` of a line of `n` pixels mirrored back into it (`BORDER_REFLECT_101`); `i < 2 n - 1`.
fn reflected(i: u32, n: u32) -> u32 {
    if (i < n) {
        return i;
    }
    return 2u * (n - 1u) - i;
}

fn level_at(x: u32, y: u32) -> u32 {
    return (source[y * params.words + x / 4u] >> (8u * (x % 4u))) & 255u;
}

@compute @workgroup_size(16, 16)
fn count(@builtin(global_invocation_id) id: vec3<u32>) {
    keep_bindings();
    let padded = vec2<u32>(params.tx * params.tw, params.ty * params.th);
    if (id.x * 4u >= padded.x || id.y >= padded.y) {
        return;
    }
    let y = reflected(id.y, params.height);
    let row = (id.y / params.th) * params.tx;
    for (var x = id.x * 4u; x < min(id.x * 4u + 4u, padded.x); x++) {
        let tile = row + x / params.tw;
        atomicAdd(&hist[tile * 256u + level_at(reflected(x, params.width), y)], 1u);
    }
}

@compute @workgroup_size(16, 16)
fn tables(@builtin(global_invocation_id) id: vec3<u32>) {
    keep_bindings();
    if (id.x >= params.tx || id.y >= params.ty) {
        return;
    }
    let base = (id.y * params.tx + id.x) * 256u;
    // As OpenCV does: cap every bin, spread the excess evenly and hand the remainder to every `step`-th bin.
    var limit = 0xFFFFFFFFu;
    var excess = 0u;
    if (params.limit > 0u) {
        limit = params.limit;
        for (var bin = 0u; bin < 256u; bin++) {
            let held = atomicLoad(&hist[base + bin]);
            excess += held - min(held, limit);
        }
    }
    let batch = excess / 256u;
    let residual = excess % 256u;
    let step = 256u / max(residual, 1u);
    var sum = 0u;
    var entry = 0u;
    for (var bin = 0u; bin < 256u; bin++) {
        let extra = select(0u, 1u, bin % step == 0u && bin / step < residual);
        sum += min(atomicLoad(&hist[base + bin]), limit) + batch + extra;
        while (entry < 255u && host[entry] <= sum) {
            entry++;
        }
        atomicStore(&hist[base + bin], entry);
    }
}

// `value` as stored in 32 bits, so that a product is rounded before it is added: no fused multiply-add.
fn rounded(value: f32) -> f32 {
    return bitcast<f32>(bitcast<u32>(value) ^ params.zero);
}

// `a * u + b * v`, each step rounded.
fn mix_of(a: f32, u: f32, b: f32, v: f32) -> f32 {
    return rounded(rounded(a * u) + rounded(b * v));
}

// The indices of the tiles before and after a position with `centres` tile centres at or before it.
fn neighbours(centres: u32, tiles: u32) -> vec2<u32> {
    return vec2<u32>(max(centres, 1u) - 1u, min(centres, tiles - 1u));
}

fn entry_of(row: u32, column: u32, level: u32) -> f32 {
    return f32(atomicLoad(&hist[(row * params.tx + column) * 256u + level]));
}

fn pixel(x: u32, y: u32) -> u32 {
    let column = COLUMNS + 3u * x;
    let line = COLUMNS + 3u * (params.width + y);
    let across = neighbours(host[column], params.tx);
    let down = neighbours(host[line], params.ty);
    let left = bitcast<f32>(host[column + 1u]);
    let right = bitcast<f32>(host[column + 2u]);
    let level = level_at(x, y);
    let above = mix_of(entry_of(down.x, across.x, level), left, entry_of(down.x, across.y, level), right);
    let below = mix_of(entry_of(down.y, across.x, level), left, entry_of(down.y, across.y, level), right);
    let value = mix_of(above, bitcast<f32>(host[line + 1u]), below, bitcast<f32>(host[line + 2u]));
    return min(u32(rounded(value + 0.5)), 255u);
}

@compute @workgroup_size(16, 16)
fn apply(@builtin(global_invocation_id) id: vec3<u32>) {
    keep_bindings();
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    var packed = 0u;
    for (var lane = 0u; lane < 4u; lane++) {
        if (id.x * 4u + lane < params.width) {
            packed |= pixel(id.x * 4u + lane, id.y) << (8u * lane);
        }
    }
    result[id.y * params.words + id.x] = packed;
}
