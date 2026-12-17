// The candidate centres of the circle transform: the cells of the accumulator above the threshold that are local
// maxima of their four neighbours (not on the border). `list[0]` counts them; each takes three words after it:
// its votes, `y * width + x`, and the radius that the radius pass leaves.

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

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> accumulator: array<u32>;
@group(0) @binding(2) var<storage, read_write> list: array<atomic<u32>>;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x < 1u || id.y < 1u || id.x + 1u >= params.width || id.y + 1u >= params.height) {
        return;
    }
    let at = id.y * params.width + id.x;
    let v = accumulator[at];
    if (v > params.votes
        && v > accumulator[at - 1u]
        && v >= accumulator[at + 1u]
        && v > accumulator[at - params.width]
        && v >= accumulator[at + params.width]) {
        let slot = atomicAdd(&list[0], 1u);
        if (slot < params.capacity) {
            atomicStore(&list[1u + 3u * slot], v);
            atomicStore(&list[2u + 3u * slot], at);
        }
    }
}
