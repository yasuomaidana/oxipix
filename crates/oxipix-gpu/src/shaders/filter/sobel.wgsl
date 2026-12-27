// The 3x3 Sobel derivative along x, `[1 2 1]^T * [-1 0 1]`, or along y, `[-1 0 1]^T * [1 2 1]`; appended to
// `derivative.wgsl`.

// The vertical half of the kernel on the four columns of word `x`: the rows above, at and below weighted
// 1 2 1 for the derivative along x, the row below less the row above for the one along y.
fn columns_of(x: u32, y: u32) -> vec4<i32> {
    let up = unpack(source[(max(y, 1u) - 1u) * params.words + x]);
    let down = unpack(source[min(y + 1u, params.height - 1u) * params.words + x]);
    if (params.axis == 1u) {
        return down - up;
    }
    return up + 2 * unpack(source[y * params.words + x]) + down;
}

// |response| of the four pixels of word `id`; lanes past the last column are 0.
fn magnitudes(id: vec2<u32>) -> vec4<u32> {
    let centre = columns_of(id.x, id.y);
    var left = vec4<i32>(centre.x, centre.xyz);
    if (id.x > 0u) {
        left.x = columns_of(id.x - 1u, id.y).w;
    }
    var right = vec4<i32>(centre.yzw, centre.w);
    if (id.x + 1u < params.words) {
        right.w = columns_of(id.x + 1u, id.y).x;
    }
    let columns = vec4<u32>(id.x * 4u) + vec4<u32>(0u, 1u, 2u, 3u);
    // The last column of the picture is its own right neighbour; the bytes after it are unspecified.
    right = select(right, centre, columns >= vec4<u32>(params.width - 1u));
    var response = right - left;
    if (params.axis == 1u) {
        response = left + 2 * centre + right;
    }
    return select(vec4<u32>(0u), vec4<u32>(abs(response)), columns < vec4<u32>(params.width));
}
