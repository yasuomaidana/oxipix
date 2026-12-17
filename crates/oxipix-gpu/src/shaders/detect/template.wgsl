// Template matching of a packed grey picture. One invocation scores four neighbouring windows, so that the
// picture is read a word at a time: the bytes of a window start `k` bytes into the word, and a funnel shift of two
// words puts four of them in one word for `dot4U8Packed`. The sums are exact in `u32` per template row and are
// added over the rows in `f32`; the squared error of a row comes from the same integers, so it has no cancellation.
// `method`: 0 SSE, 1 normalized SSE, 2 cross-correlation, 3 normalized cross-correlation.

struct Params {
    words: u32,
    template_width: u32,
    template_words: u32,
    template_height: u32,
    positions: u32,
    rows: u32,
    method: u32,
    template_energy: f32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read> needle: array<u32>;
@group(0) @binding(3) var<storage, read_write> scores: array<f32>;

fn bytes(a: u32, b: u32) -> u32 {
    return dot(unpack4xU8(a), unpack4xU8(b));
}

// The four bytes of the picture that start `k` bytes (0 to 3) into word `at`, masked to `keep`.
fn shifted(at: u32, k: u32, keep: u32) -> u32 {
    let end = arrayLength(&source) - 1u;
    let word = source[min(at, end)];
    let high = (source[min(at + 1u, end)] << 1u) << (31u - 8u * k);
    return select((word >> (8u * k)) | high, word, k == 0u) & keep;
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let first = id.x * 4u;
    if (first >= params.positions || id.y >= params.rows) {
        return;
    }
    let last = params.template_words - 1u;
    let tail = params.template_width & 3u;
    let tail_keep = select(0xffffffffu, (1u << (tail * 8u)) - 1u, tail != 0u);
    var sse = vec4<f32>(0.0);
    var dots = vec4<f32>(0.0);
    var energy = vec4<f32>(0.0);
    for (var ty = 0u; ty < params.template_height; ty++) {
        let row = (id.y + ty) * params.words + id.x;
        let base = ty * params.template_words;
        var row_sse = vec4<u32>(0u);
        var row_dot = vec4<u32>(0u);
        var row_energy = vec4<u32>(0u);
        for (var j = 0u; j < params.template_words; j++) {
            let t = needle[base + j];
            let keep = select(0xffffffffu, tail_keep, j == last);
            let at = row + j;
            let w = vec4<u32>(shifted(at, 0u, keep), shifted(at, 1u, keep), shifted(at, 2u, keep), shifted(at, 3u, keep));
            let tt = bytes(t, t);
            let wt = vec4<u32>(bytes(w.x, t), bytes(w.y, t), bytes(w.z, t), bytes(w.w, t));
            let ww = vec4<u32>(bytes(w.x, w.x), bytes(w.y, w.y), bytes(w.z, w.z), bytes(w.w, w.w));
            row_dot += wt;
            row_energy += ww;
            row_sse += ww + vec4<u32>(tt) - 2u * wt;
        }
        sse += vec4<f32>(row_sse);
        dots += vec4<f32>(row_dot);
        energy += vec4<f32>(row_energy);
    }
    let norm = sqrt(energy * params.template_energy);
    var score = sse;
    switch params.method {
        case 1u: {
            score = select(sse, sse / norm, norm > vec4<f32>(0.0));
        }
        case 2u: {
            score = dots;
        }
        case 3u: {
            score = select(vec4<f32>(0.0), dots / norm, norm > vec4<f32>(0.0));
        }
        default: {}
    }
    let out = id.y * params.positions + first;
    scores[out] = score.x;
    if (first + 1u < params.positions) { scores[out + 1u] = score.y; }
    if (first + 2u < params.positions) { scores[out + 2u] = score.z; }
    if (first + 3u < params.positions) { scores[out + 3u] = score.w; }
}
