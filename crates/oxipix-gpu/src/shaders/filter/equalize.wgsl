// Histogram equalisation of a packed grey picture, equal to the CPU on every byte. Four passes over the same
// bindings:
//
//   clear: zeroes the 256 counters.
//   count: each workgroup counts its pixels in shared memory, then adds its 256 counters to the global ones.
//   table: one invocation per level sums the counters up to its level and finds the first non-empty one, then
//          computes round((sum - first) / (total - first) * 255) as the CPU does (see `level`).
//   apply: looks every pixel up in the table.
//
// `scratch` holds the 256 counters, then the 256 table entries.
//
// The CPU rounds the `f64` value `(sum / n) * 255`. That is round-half-up of `255 * sum / n` computed exactly:
// the two roundings of the `f64` could only matter at an exact half, and every exact half is `s / t` in lowest
// terms with `t = 2 d`, `d` dividing 255 and `s` odd, of which there are 432; for each, the `f64` rounds up (the
// `exact_halves_round_up` test of the host walks them all).

struct Params {
    width: u32,
    height: u32,
    words: u32,
    pixels: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> scratch: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

const TABLE: u32 = 256u;

var<workgroup> local: array<atomic<u32>, 256>;

// Every entry point reads every binding, so that the pipelines share one layout; `words` is never 0.
fn keep_bindings() {
    if (params.words == 0u) {
        result[0] = source[0] + atomicLoad(&scratch[0]);
    }
}

@compute @workgroup_size(16, 16)
fn clear(@builtin(local_invocation_index) i: u32) {
    keep_bindings();
    atomicStore(&scratch[i], 0u);
}

@compute @workgroup_size(16, 16)
fn count(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) i: u32,
) {
    keep_bindings();
    atomicStore(&local[i], 0u);
    workgroupBarrier();
    if (id.x < params.words && id.y < params.height) {
        let word = source[id.y * params.words + id.x];
        for (var lane = 0u; lane < 4u; lane++) {
            if (id.x * 4u + lane < params.width) {
                atomicAdd(&local[(word >> (8u * lane)) & 255u], 1u);
            }
        }
    }
    workgroupBarrier();
    let mine = atomicLoad(&local[i]);
    if (mine > 0u) {
        atomicAdd(&scratch[i], mine);
    }
}

// round(255 * s / t), half up, for 0 < s < t < 2^27.
fn level(s: u32, t: u32) -> u32 {
    // The quotient from `f32`, which is off by at most one; the remainder `255 s - q t` is small enough to be
    // exact in wrapping 32-bit arithmetic, so it settles the quotient.
    var q = u32(f32(s) * 255.0 / f32(t));
    var r = i32(255u * s - q * t);
    while (r < 0) {
        q -= 1u;
        r += i32(t);
    }
    while (r >= i32(t)) {
        q += 1u;
        r -= i32(t);
    }
    // An exact half rounds up, as it does in the `f64`.
    return select(q, q + 1u, 2 * r >= i32(t));
}

@compute @workgroup_size(16, 16)
fn table(@builtin(local_invocation_index) i: u32) {
    keep_bindings();
    var first = 0u;
    var below = 0u;
    var at = 0u;
    while (at < 256u && atomicLoad(&scratch[at]) == 0u) {
        at++;
    }
    first = atomicLoad(&scratch[min(at, 255u)]);
    for (var j = 0u; j <= i; j++) {
        below += atomicLoad(&scratch[j]);
    }
    let total = params.pixels;
    var entry = i;
    if (first != total) {
        let s = max(below, first) - first;
        let t = total - first;
        entry = 0u;
        if (s > 0u) {
            entry = min(select(255u, level(s, t), s < t), 255u);
        }
    }
    atomicStore(&scratch[TABLE + i], entry);
}

@compute @workgroup_size(16, 16)
fn apply(@builtin(global_invocation_id) id: vec3<u32>) {
    keep_bindings();
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    let word = source[id.y * params.words + id.x];
    var packed = 0u;
    for (var lane = 0u; lane < 4u; lane++) {
        if (id.x * 4u + lane < params.width) {
            packed |= atomicLoad(&scratch[TABLE + ((word >> (8u * lane)) & 255u)]) << (8u * lane);
        }
    }
    result[id.y * params.words + id.x] = packed;
}
