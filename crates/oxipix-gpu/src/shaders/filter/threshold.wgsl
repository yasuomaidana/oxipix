// Binary threshold of a packed grey picture, with Otsu's level found on the device.
//   histogram: per-workgroup counts merged into `stats[0..256]`
//   level:     one invocation picks the level that maximises the between-class variance into `stats[256]`
//   main:      255 where the pixel is above `stats[256]`, else 0
// One invocation of `histogram` and `main` handles one word: four pixels. The bytes of a row after its last
// pixel are unspecified when read and written as 0.

struct Params {
    width: u32,
    height: u32,
    words: u32,
};

@group(0) @binding(0) var<storage, read> source: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
// 256 counts, then the level.
@group(0) @binding(2) var<storage, read_write> stats: array<atomic<u32>, 257>;
@group(0) @binding(3) var<storage, read_write> result: array<u32>;

// The entry points share one bind group layout, so each must use every binding; a picture has a width.
fn use_every_binding() {
    if (params.width == 0u) {
        result[0] = source[0] + atomicLoad(&stats[0]);
    }
}

var<workgroup> local: array<atomic<u32>, 256>;

@compute @workgroup_size(16, 16)
fn histogram(
    @builtin(global_invocation_id) id: vec3<u32>,
    @builtin(local_invocation_index) slot: u32,
) {
    use_every_binding();
    atomicStore(&local[slot], 0u);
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
    let count = atomicLoad(&local[slot]);
    if (count > 0u) {
        atomicAdd(&stats[slot], count);
    }
}

@compute @workgroup_size(1)
fn level() {
    use_every_binding();
    var total = 0u;
    var sum_all = 0.0;
    for (var i = 0u; i < 256u; i++) {
        let count = atomicLoad(&stats[i]);
        total += count;
        sum_all += f32(i) * f32(count);
    }
    var below = 0u;
    var sum_below = 0.0;
    var best = -1.0;
    var chosen = 0u;
    for (var i = 0u; i < 256u; i++) {
        let count = atomicLoad(&stats[i]);
        below += count;
        sum_below += f32(i) * f32(count);
        let above = total - below;
        if (below == 0u || above == 0u) {
            continue;
        }
        let m_below = sum_below / f32(below);
        let m_above = (sum_all - sum_below) / f32(above);
        let spread = m_below - m_above;
        let variance = f32(below) * f32(above) * spread * spread;
        if (variance > best) {
            best = variance;
            chosen = i;
        }
    }
    atomicStore(&stats[256], chosen);
}

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.words || id.y >= params.height) {
        return;
    }
    let threshold = atomicLoad(&stats[256]);
    let word = source[id.y * params.words + id.x];
    let pixels = (vec4<u32>(word) >> vec4<u32>(0u, 8u, 16u, 24u)) & vec4<u32>(255u);
    let columns = vec4<u32>(id.x * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
    let above = (pixels > vec4<u32>(threshold)) & (columns < vec4<u32>(params.width));
    let v = select(vec4<u32>(0u), vec4<u32>(255u), above) << vec4<u32>(0u, 8u, 16u, 24u);
    result[id.y * params.words + id.x] = v.x | v.y | v.z | v.w;
}
