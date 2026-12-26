//! AVX2 bilinear blend for 3- and 4-channel pictures, eight pixels at a time.
//!
//! The two neighbours of a row are one 8-byte load, as in the NEON kernel; four such loads fill a register. The
//! loads are scalar ones: gathers are slower on the processors this was measured on.

use super::{Located, Picture, rows};
use crate::geometry::bilinear::CHUNK;
use std::arch::x86_64::{
    __m256i, _mm_loadu_si128, _mm_storeu_si128, _mm256_add_epi16, _mm256_add_epi32,
    _mm256_andnot_si256, _mm256_broadcastsi128_si256, _mm256_castsi256_si128, _mm256_cmpeq_epi32,
    _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_mullo_epi16,
    _mm256_or_si256, _mm256_packs_epi32, _mm256_packus_epi16, _mm256_permute4x64_epi64,
    _mm256_set_epi64x, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_setzero_si256,
    _mm256_shuffle_epi8, _mm256_shuffle_epi32, _mm256_slli_epi16, _mm256_slli_epi32,
    _mm256_srli_epi32, _mm256_sub_epi16, _mm256_sub_epi32, _mm256_testc_si256, _mm256_testz_si256,
    _mm256_unpackhi_epi16, _mm256_unpacklo_epi16, _mm256_xor_si256,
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

/// The two rows of neighbours of a group that does not lie wholly inside the picture, or ends the chunk or the
/// picture: zeros for the pixels outside and for those from `n` on.
#[inline(never)]
fn some_outside(
    picture: Picture,
    row: &[u32; CHUNK],
    offsets: [usize; LANES],
    i: usize,
    n: usize,
) -> ([u64; LANES], [u64; LANES]) {
    let (mut top, mut bottom) = ([0; LANES], [0; LANES]);
    for (k, at) in offsets.into_iter().enumerate() {
        if i + k < n && row[i + k] != u32::MAX {
            (top[k], bottom[k]) = rows(picture, at);
        }
    }
    (top, bottom)
}

/// The eight blended pixels from `i` on, four bytes each; those from `n` on are of no use.
#[inline]
#[target_feature(enable = "avx2")]
fn group<const C: usize>(picture: Picture, located: Located, i: usize, n: usize) -> __m256i {
    let row = eight(located.row, i);
    let outside = _mm256_cmpeq_epi32(row, _mm256_set1_epi32(-1));
    if _mm256_testc_si256(outside, _mm256_set1_epi32(-1)) == 1 {
        return _mm256_setzero_si256();
    }
    // Rows of pixels inside the source are below the height, so their offsets cannot wrap; an outside pixel (row
    // `u32::MAX`) is told apart by its row, whatever its offset came to.
    let offsets: [usize; LANES] = std::array::from_fn(|k| {
        (located.row[i + k] as usize)
            .wrapping_mul(picture.width)
            .wrapping_add(located.column[i + k] as usize)
            .wrapping_mul(C)
    });
    let inside = _mm256_testz_si256(outside, outside) == 1;
    let furthest = offsets.into_iter().fold(0, usize::max);
    // Most groups lie wholly inside the picture: they load with no branch for each pixel.
    let (top, bottom) = if inside && i + LANES <= n && furthest < picture.whole {
        let start = picture.bytes.as_ptr();
        // SAFETY: every offset is below `whole`, so eight bytes are inside the picture from it and from `down`
        // bytes further on, see `Picture::new`; a `u64` is read without alignment.
        let load = |at: usize| unsafe { start.add(at).cast::<u64>().read_unaligned() };
        (offsets.map(load), offsets.map(|at| load(at + picture.down)))
    } else {
        some_outside(picture, located.row, offsets, i, n)
    };
    let four =
        |a: u64, b: u64, c: u64, d: u64| _mm256_set_epi64x(d as i64, c as i64, b as i64, a as i64);
    let halves = |[a, b, c, d, e, f, g, h]: [u64; LANES]| [four(a, b, c, d), four(e, f, g, h)];
    let (tops, bottoms) = (halves(top), halves(bottom));

    let fx = eight(located.fx, i);
    // Outside pixels read zeros, so only the weights that add up to 4096 matter for them.
    let fy = _mm256_andnot_si256(outside, eight(located.fy, i));
    let fy = _mm256_or_si256(
        _mm256_sub_epi32(_mm256_set1_epi32(4096), fy),
        _mm256_slli_epi32::<16>(fy),
    );
    // Lanes `0, 1` of a half for its two pixels, in `fx` as 16-bit lanes and in `fy` as pairs.
    let spread = twice([0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5]);
    let half = |top: __m256i, bottom: __m256i, fx: __m256i, fy: __m256i| {
        let fx = _mm256_shuffle_epi8(fx, spread);
        between(across::<C>(top, fx), across::<C>(bottom, fx), fy)
    };
    let low = half(
        tops[0],
        bottoms[0],
        _mm256_permute4x64_epi64::<0b01_01_00_00>(fx),
        _mm256_permute4x64_epi64::<0b01_01_00_00>(fy),
    );
    let high = half(
        tops[1],
        bottoms[1],
        _mm256_permute4x64_epi64::<0b11_11_10_10>(fx),
        _mm256_permute4x64_epi64::<0b11_11_10_10>(fy),
    );
    _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(low, high))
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
        let pixels = group::<C>(picture, located, i, n);
        store::<C>(&mut out[i * C..], pixels);
    }
}
