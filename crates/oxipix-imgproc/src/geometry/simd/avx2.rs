//! AVX2 bilinear blend for 3- and 4-channel pictures, eight pixels at a time.
//!
//! The two neighbours of a row are one 8-byte load, as in the NEON kernel; four such loads fill a register. The
//! loads are scalar ones: gathers are slower on the processors this was measured on.

use super::{Bounds, Located, LocatedMut, Picture, rows};
use std::arch::x86_64::{
    __m256i, _CMP_GE_OQ, _CMP_LE_OQ, _mm_loadl_epi64, _mm_loadu_si128, _mm_storeu_si128,
    _mm_unpacklo_epi64, _mm256_add_epi16, _mm256_add_epi32, _mm256_add_ps, _mm256_and_ps,
    _mm256_and_si256, _mm256_broadcastsi128_si256, _mm256_castps_si256, _mm256_castsi256_si128,
    _mm256_cmp_ps, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32, _mm256_cvtepi32_epi64,
    _mm256_cvttps_epi32, _mm256_extracti128_si256, _mm256_loadu_ps, _mm256_loadu_si256,
    _mm256_madd_epi16, _mm256_min_epu32, _mm256_mul_ps, _mm256_mullo_epi16, _mm256_mullo_epi32,
    _mm256_or_si256, _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute4x64_epi64,
    _mm256_set_epi64x, _mm256_set_m128i, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_set1_ps,
    _mm256_setzero_ps, _mm256_setzero_si256, _mm256_shuffle_epi8, _mm256_shuffle_epi32,
    _mm256_slli_epi16, _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_si256, _mm256_sub_epi16,
    _mm256_sub_epi32, _mm256_testc_si256, _mm256_testz_si256, _mm256_unpackhi_epi16,
    _mm256_unpacklo_epi16, _mm256_xor_si256,
};

/// Pixels blended in one step.
const LANES: usize = 8;

/// Byte selections that take the left or the right neighbour (`offset` 0 or `C`) of four pixels, two in each half
/// of a register as `[left, right]` in eight bytes, to four 16-bit lanes a pixel. With three channels the fourth
/// lane of a pixel holds a byte that is not used.
const fn neighbours(offset: u8) -> [u8; 16] {
    let mut lanes = [0x80; 16];
    let mut k = 0;
    while k < 8 {
        lanes[2 * k] = (8 * (k / 4) + k % 4) as u8 + offset;
        k += 1;
    }
    lanes
}

/// The same 16 bytes in both halves of a register.
#[inline]
#[target_feature(enable = "avx2")]
fn twice(bytes: [u8; 16]) -> __m256i {
    // SAFETY: sixteen bytes to read.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) })
}

/// Eight `u32` lanes of a chunk from `i` on.
#[inline]
#[target_feature(enable = "avx2")]
fn eight(lanes: &[u32], i: usize) -> __m256i {
    let lanes: &[u32; LANES] = lanes[i..].first_chunk().expect("chunks hold whole groups");
    // SAFETY: eight `u32` to read.
    unsafe { _mm256_loadu_si256(lanes.as_ptr().cast()) }
}

/// `256 * left + (right - left) * fx` of one row of four pixels, four channels each.
#[inline]
#[target_feature(enable = "avx2")]
fn across<const C: usize>(both: __m256i, fx: __m256i) -> __m256i {
    let left = _mm256_shuffle_epi8(both, twice(const { neighbours(0) }));
    let right = _mm256_shuffle_epi8(both, twice(neighbours(C as u8)));
    // Every step wraps; the result is in `0..=255 * 256`.
    _mm256_add_epi16(
        _mm256_slli_epi16::<8>(left),
        _mm256_mullo_epi16(_mm256_sub_epi16(right, left), fx),
    )
}

/// `((top * (4096 - fy) + bottom * fy) >> 16) + 8 >> 4` of four pixels; `weights` holds the two 16-bit weights of
/// each pixel in all four of its 32-bit lanes' halves, the lower pixels of the halves in `first`.
#[inline]
#[target_feature(enable = "avx2")]
fn between(top: __m256i, bottom: __m256i, weights: __m256i) -> __m256i {
    // `madd` takes signed lanes: the values are moved down by 32768, and since the two weights add up to 4096 the
    // sum is put right by adding `32768 * 4096`, along with the half of the last rounding.
    let bias = _mm256_set1_epi16(i16::MIN);
    let (top, bottom) = (_mm256_xor_si256(top, bias), _mm256_xor_si256(bottom, bias));
    let round = _mm256_set1_epi32((1 << 27) + (8 << 16));
    let blend = |pairs: __m256i, weights: __m256i| {
        _mm256_srli_epi32::<20>(_mm256_add_epi32(_mm256_madd_epi16(pairs, weights), round))
    };
    let first = blend(
        _mm256_unpacklo_epi16(top, bottom),
        _mm256_shuffle_epi32::<0x00>(weights),
    );
    let second = blend(
        _mm256_unpackhi_epi16(top, bottom),
        _mm256_shuffle_epi32::<0x55>(weights),
    );
    _mm256_packs_epi32(first, second)
}

/// The two rows of neighbours of eight pixels, four in each register: the eight bytes from each pixel offset
/// (in pixels, not bytes) and from `down` bytes further on, zeros where `inside` is zero. The offset of a pixel
/// that is not inside must be that of a pixel of the picture.
///
/// The bytes go from the picture straight into vector registers: collected in an array first, they would be read
/// back wider than they were stored, which stalls the processor on every group.
#[inline]
#[target_feature(enable = "avx2")]
fn neighbourhoods<const C: usize>(
    picture: Picture,
    pixels: __m256i,
    inside: __m256i,
) -> ([__m256i; 2], [__m256i; 2]) {
    let mut offsets = [0u32; LANES];
    // SAFETY: eight `u32` to write.
    unsafe { _mm256_storeu_si256(offsets.as_mut_ptr().cast(), pixels) };
    // `pixel * C < whole` for every pixel; neither side is above `i32::MAX`, see `fits`.
    let limit = _mm256_set1_epi32(picture.whole.div_ceil(C) as i32);
    let near = _mm256_cmpgt_epi32(limit, pixels);
    let (top, bottom) = if _mm256_testc_si256(near, _mm256_set1_epi32(-1)) == 1 {
        let start = picture.bytes.as_ptr();
        let load = |k: usize, down: usize| {
            // SAFETY: every offset is below `whole`, so eight bytes are inside the picture from it and from
            // `down` bytes further on, see `Picture::new`.
            unsafe { _mm_loadl_epi64(start.add(offsets[k] as usize * C + down).cast()) }
        };
        let two = |k: usize, down: usize| _mm_unpacklo_epi64(load(k, down), load(k + 1, down));
        let row = |down: usize| {
            [
                _mm256_set_m128i(two(2, down), two(0, down)),
                _mm256_set_m128i(two(6, down), two(4, down)),
            ]
        };
        (row(0), row(picture.down))
    } else {
        at_the_edge(picture, offsets.map(|pixel| pixel as usize * C))
    };
    let masks = [
        _mm256_cvtepi32_epi64(_mm256_castsi256_si128(inside)),
        _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(inside)),
    ];
    let kept = |rows: [__m256i; 2]| {
        [
            _mm256_and_si256(rows[0], masks[0]),
            _mm256_and_si256(rows[1], masks[1]),
        ]
    };
    (kept(top), kept(bottom))
}

/// [`neighbourhoods`] of a group that reaches the last bytes of the picture.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn at_the_edge(picture: Picture, offsets: [usize; LANES]) -> ([__m256i; 2], [__m256i; 2]) {
    let taps = offsets.map(|at| rows(picture, at));
    let four = |from: usize, row: fn((u64, u64)) -> u64| {
        let lane = |k: usize| row(taps[from + k]) as i64;
        _mm256_set_epi64x(lane(3), lane(2), lane(1), lane(0))
    };
    (
        [four(0, |tap| tap.0), four(4, |tap| tap.0)],
        [four(0, |tap| tap.1), four(4, |tap| tap.1)],
    )
}

/// Eight blended pixels, four bytes each, from their neighbours (zeros outside the source) and their weights of
/// the right and lower neighbours; `fy` must be at most 4096, `fx` anything where the neighbours are zero.
#[inline]
#[target_feature(enable = "avx2")]
fn mix<const C: usize>(
    (top, bottom): ([__m256i; 2], [__m256i; 2]),
    fx: __m256i,
    fy: __m256i,
) -> __m256i {
    let fy = _mm256_or_si256(
        _mm256_sub_epi32(_mm256_set1_epi32(4096), fy),
        _mm256_slli_epi32::<16>(fy),
    );
    // Lanes `0, 1` of a half for its two pixels, in `fx` as 16-bit lanes.
    let spread = twice([0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5]);
    let half = |top: __m256i, bottom: __m256i, fx: __m256i, fy: __m256i| {
        let fx = _mm256_shuffle_epi8(fx, spread);
        between(across::<C>(top, fx), across::<C>(bottom, fx), fy)
    };
    let low = half(
        top[0],
        bottom[0],
        _mm256_permute4x64_epi64::<0b01_01_00_00>(fx),
        _mm256_permute4x64_epi64::<0b01_01_00_00>(fy),
    );
    let high = half(
        top[1],
        bottom[1],
        _mm256_permute4x64_epi64::<0b11_11_10_10>(fx),
        _mm256_permute4x64_epi64::<0b11_11_10_10>(fy),
    );
    _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(low, high))
}

/// The eight blended pixels from `i` on of a located chunk; those past the pixels asked for are of no use (they
/// were located earlier, or never and read the first pixel).
#[inline]
#[target_feature(enable = "avx2")]
fn group<const C: usize>(picture: Picture, located: Located, i: usize) -> __m256i {
    let row = eight(located.row, i);
    let outside = _mm256_cmpeq_epi32(row, _mm256_set1_epi32(-1));
    let inside = _mm256_xor_si256(outside, _mm256_set1_epi32(-1));
    if _mm256_testz_si256(inside, inside) == 1 {
        return _mm256_setzero_si256();
    }
    // Offsets fit 32 bits: `fits` is asked of the picture before this kernel is chosen.
    let pixels = _mm256_add_epi32(
        _mm256_mullo_epi32(row, _mm256_set1_epi32(picture.width as i32)),
        eight(located.column, i),
    );
    let rows = neighbourhoods::<C>(picture, _mm256_and_si256(pixels, inside), inside);
    let fy = _mm256_and_si256(eight(located.fy, i), inside);
    mix::<C>(rows, eight(located.fx, i), fy)
}

/// Writes the pixels of `group`, four bytes each, as `C`-channel pixels from the start of `out`, as many as it
/// holds: in whole registers where there is room (the next pixels overwrite the excess).
#[inline]
#[target_feature(enable = "avx2")]
fn store<const C: usize>(out: &mut [u8], group: __m256i) {
    // The first `C` bytes of each of the four pixels of a half, side by side.
    let kept: [u8; 16] = std::array::from_fn(|k| (k + k / C * (4 - C)) as u8);
    // The identity with four channels.
    let packed = _mm256_shuffle_epi8(group, twice(kept));
    // Where the second half goes, and the bytes a whole write of both covers.
    let (second, len) = (4 * C, 4 * C + 16);
    let write = |to: &mut [u8]| {
        assert!(to.len() >= len);
        // SAFETY: sixteen bytes at 0 and at `second`, the last of which ends at `len`.
        unsafe {
            _mm_storeu_si128(to.as_mut_ptr().cast(), _mm256_castsi256_si128(packed));
            _mm_storeu_si128(
                to.as_mut_ptr().add(second).cast(),
                _mm256_extracti128_si256::<1>(packed),
            );
        }
    };
    if out.len() >= len {
        write(out);
    } else {
        let mut end = [0u8; 32];
        write(&mut end);
        let n = out.len().min(LANES * C);
        out[..n].copy_from_slice(&end[..n]);
    }
}

/// Blends the first `out.len() / C` located pixels into `out`; `C` is 3 or 4.
#[target_feature(enable = "avx2")]
pub(super) fn blend<const C: usize>(picture: Picture, located: Located, out: &mut [u8]) {
    let n = out.len() / C;
    for i in (0..n).step_by(LANES) {
        let pixels = group::<C>(picture, located, i);
        store::<C>(&mut out[i * C..], pixels);
    }
}

/// The last positions of a row, filled up to eight with one outside every picture.
#[cold]
#[inline(never)]
fn padded(positions: &[(f32, f32)]) -> [(f32, f32); LANES] {
    let mut eight = [(-1.0, -1.0); LANES];
    eight[..positions.len()].copy_from_slice(positions);
    eight
}

/// Locates up to a chunk of source `positions` eight at a time, into the lanes of `located`: the top-left
/// neighbour (the row of a position outside the source, or of a lane past the last position, is `u32::MAX`) and
/// the weights. Says whether any position is inside the source.
///
/// The rounding is `f32::round` for the positions inside the picture, none of which is negative: the addition of
/// the largest number below one half and a truncation.
#[target_feature(enable = "avx2")]
pub(super) fn locate(bounds: Bounds, positions: &[(f32, f32)], located: LocatedMut) -> bool {
    let zero = _mm256_setzero_ps();
    let (right, bottom) = (
        _mm256_set1_ps(bounds.limit.0),
        _mm256_set1_ps(bounds.limit.1),
    );
    let (sx, sy) = (_mm256_set1_ps(256.0), _mm256_set1_ps(4096.0));
    let half = _mm256_set1_ps(0.499_999_97);
    let (last_x, last_y) = (
        _mm256_set1_epi32(bounds.last.0 as i32),
        _mm256_set1_epi32(bounds.last.1 as i32),
    );
    let mut any = _mm256_setzero_si256();
    let lanes = located
        .column
        .as_chunks_mut::<LANES>()
        .0
        .iter_mut()
        .zip(located.row.as_chunks_mut::<LANES>().0)
        .zip(located.fx.as_chunks_mut::<LANES>().0)
        .zip(located.fy.as_chunks_mut::<LANES>().0);
    for (group, (((column, row), fx), fy)) in positions.chunks(LANES).zip(lanes) {
        let group: [(f32, f32); LANES] = group.try_into().unwrap_or_else(|_| padded(group));
        let (us, vs) = (group.map(|p| p.0), group.map(|p| p.1));
        // SAFETY: eight `f32` to read from each.
        let (u, v) = unsafe { (_mm256_loadu_ps(us.as_ptr()), _mm256_loadu_ps(vs.as_ptr())) };
        // Ordered comparisons, false for NaN.
        let across = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GE_OQ>(u, zero),
            _mm256_cmp_ps::<_CMP_LE_OQ>(u, right),
        );
        let down = _mm256_and_ps(
            _mm256_cmp_ps::<_CMP_GE_OQ>(v, zero),
            _mm256_cmp_ps::<_CMP_LE_OQ>(v, bottom),
        );
        let inside = _mm256_castps_si256(_mm256_and_ps(across, down));
        any = _mm256_or_si256(any, inside);
        // What the conversion makes of a position outside the source is not used.
        let fixed = |at, scale| _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(at, scale), half));
        let (xi, yi) = (fixed(u, sx), fixed(v, sy));
        let x0 = _mm256_min_epu32(_mm256_srli_epi32::<8>(xi), last_x);
        let y0 = _mm256_min_epu32(_mm256_srli_epi32::<12>(yi), last_y);
        let put = |to: &mut [u32; LANES], lanes: __m256i| {
            // SAFETY: eight `u32` to write.
            unsafe { _mm256_storeu_si256(to.as_mut_ptr().cast(), lanes) };
        };
        put(column, x0);
        // `u32::MAX`, all ones, marks a position outside.
        put(
            row,
            _mm256_or_si256(y0, _mm256_xor_si256(inside, _mm256_set1_epi32(-1))),
        );
        put(fx, _mm256_sub_epi32(xi, _mm256_slli_epi32::<8>(x0)));
        put(fy, _mm256_sub_epi32(yi, _mm256_slli_epi32::<12>(y0)));
    }
    _mm256_testz_si256(any, any) == 0
}
