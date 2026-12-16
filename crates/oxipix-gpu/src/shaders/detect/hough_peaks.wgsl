// The peaks of the line transform's accumulator: the cells above the threshold that are local maxima of their four
// neighbours. `list[0]` counts them; each takes two words after it, its votes and `rho index * 180 + angle`.

struct Params {
    width: u32,
    height: u32,
    words: u32,
    rho_count: u32,
    threshold: u32,
    capacity: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> accumulator: array<u32>;
@group(0) @binding(2) var<storage, read_write> list: array<atomic<u32>>;

const ANGLES: u32 = 180u;

@compute @workgroup_size(16, 16)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= params.rho_count || id.y >= ANGLES) {
        return;
    }
    let stride = params.rho_count + 2u;
    let at = (id.y + 1u) * stride + id.x + 1u;
    let v = accumulator[at];
    if (v > params.threshold
        && v > accumulator[at - 1u]
        && v >= accumulator[at + 1u]
        && v > accumulator[at - stride]
        && v >= accumulator[at + stride]) {
        let slot = atomicAdd(&list[0], 1u);
        if (slot < params.capacity) {
            atomicStore(&list[1u + 2u * slot], v);
            atomicStore(&list[2u + 2u * slot], id.x * ANGLES + id.y);
        }
    }
}
