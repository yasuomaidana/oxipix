// The 4-neighbour Laplacian `[[0 1 0] [1 -4 1] [0 1 0]]`; appended to `derivative.wgsl`.

// |response| of the four pixels of word `id`; lanes past the last column are 0.
fn magnitudes(id: vec2<u32>) -> vec4<u32> {
    let row = id.y * params.words;
    let up = (max(id.y, 1u) - 1u) * params.words;
    let down = min(id.y + 1u, params.height - 1u) * params.words;
    let centre = unpack(source[row + id.x]);
    var left = vec4<i32>(centre.x, centre.xyz);
    if (id.x > 0u) {
        left.x = unpack(source[row + id.x - 1u]).w;
    }
    var right = vec4<i32>(centre.yzw, centre.w);
    if (id.x + 1u < params.words) {
        right.w = unpack(source[row + id.x + 1u]).x;
    }
    let columns = vec4<u32>(id.x * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
    // The last column of the picture is its own right neighbour; the bytes after it are unspecified.
    right = select(right, centre, columns >= vec4<u32>(params.width - 1u));
    let ring = unpack(source[up + id.x]) + unpack(source[down + id.x]) + left + right;
    return select(vec4<u32>(0u), vec4<u32>(abs(ring - 4 * centre)), columns < vec4<u32>(params.width));
}
