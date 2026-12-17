// The radius of each candidate centre: the radius whose two neighbouring integer radii hold the most edge pixels
// around the centre (the smallest on a tie), or 0 when that is fewer than `votes`. One workgroup per candidate: its
// invocations share the bins of the distances. Distances are binned by their squares, which are exact integers, so
// no square root decides a bin.

struct Params {
    width: u32,
    height: u32,
    words: u32,
    min_radius: u32,
    max_radius: u32,
    votes: u32,
    capacity: u32,
    groups: u32,
};

@group(0) @binding(0) var<storage, read> edges: array<u32>;
@group(0) @binding(1) var<uniform> params: Params;
@group(0) @binding(2) var<storage, read_write> list: array<u32>;

// Radii up to 509 (`max_radius + 3` bins).
const BINS: u32 = 512u;
var<workgroup> bins: array<atomic<u32>, BINS>;

@compute @workgroup_size(16, 16)
fn main(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let slot = group.y * params.groups + group.x;
    if (slot >= params.capacity) {
        return;
    }
    for (var i = lane; i < BINS; i += 256u) {
        atomicStore(&bins[i], 0u);
    }
    workgroupBarrier();
    let at = list[2u + 3u * slot];
    let centre = vec2<i32>(i32(at % params.width), i32(at / params.width));
    let reach = i32(params.max_radius) + 1;
    let low = max(centre - reach, vec2<i32>(0));
    let high = min(centre + reach, vec2<i32>(i32(params.width), i32(params.height)) - 1);
    let size = high - low + 1;
    let inner = i32(params.min_radius) - 1;
    let lowest = u32(inner * inner);
    let outer = i32(params.max_radius) + 1;
    let highest = u32(outer * outer);
    for (var t = i32(lane); t < size.x * size.y; t += 256) {
        let p = low + vec2<i32>(t % size.x, t / size.x);
        if (((edges[u32(p.y) * params.words + u32(p.x) / 4u] >> (8u * (u32(p.x) % 4u))) & 255u) == 0u) {
            continue;
        }
        let d = p - centre;
        let squared = u32(d.x * d.x + d.y * d.y);
        if (squared < lowest || squared > highest) {
            continue;
        }
        // The integer nearest to the square root: k with k*k - k < squared <= k*k + k.
        var k = u32(sqrt(f32(squared)) + 0.5);
        if (squared > k * k + k) {
            k += 1u;
        } else if (k > 0u && squared + k <= k * k) {
            k -= 1u;
        }
        atomicAdd(&bins[k], 1u);
    }
    workgroupBarrier();
    if (lane == 0u) {
        var best = 0u;
        var radius = params.min_radius;
        for (var r = params.min_radius; r <= params.max_radius; r++) {
            let count = atomicLoad(&bins[r - 1u]) + atomicLoad(&bins[r]) + atomicLoad(&bins[r + 1u]);
            if (count > best) {
                best = count;
                radius = r;
            }
        }
        list[3u + 3u * slot] = select(0u, radius, best >= params.votes);
    }
}
