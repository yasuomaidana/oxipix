//! AVX2 bilinear blend for 3- and 4-channel pictures, eight pixels at a time.
//!
//! The two neighbours of a row are one 8-byte load, as in the NEON kernel. The loads are scalar ones, collected
//! for a whole chunk before it is blended: gathers are slower on the processors this was measured on.

use super::{Located, Near, Picture, rows};
use crate::geometry::bilinear::CHUNK;
use std::arch::x86_64::{
    __m256i, _MM_HINT_T0, _mm_loadu_si128, _mm_prefetch, _mm_storeu_si128, _mm256_add_epi16,
    _mm256_add_epi32, _mm256_and_si256, _mm256_andnot_si256, _mm256_broadcastsi128_si256,
    _mm256_castsi256_si128, _mm256_cmpeq_epi32, _mm256_cmpgt_epi32, _mm256_extracti128_si256,
    _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16, _mm256_mullo_epi16,
    _mm256_mullo_epi32, _mm256_or_si256, _mm256_packs_epi32, _mm256_packus_epi16,
    _mm256_permute4x64_epi64, _mm256_set1_epi16, _mm256_set1_epi32, _mm256_shuffle_epi8,
    _mm256_shuffle_epi32, _mm256_slli_epi16, _mm256_slli_epi32, _mm256_srli_epi32,
    _mm256_storeu_si256, _mm256_sub_epi32, _mm256_testc_si256, _mm256_unpackhi_epi16,
    _mm256_unpacklo_epi16, _mm256_xor_si256,
};
use std::mem::MaybeUninit;

/// Pixels blended in one step.
pub(super) const LANES: usize = 8;

/// Byte selection that takes the neighbours of four pixels, two in each half of a register as `[left, right]`
/// in eight bytes, to four 16-bit lanes a pixel: the left neighbour in the low byte of a lane and the right one
/// in the high byte. With three channels the fourth lane of a pixel holds bytes that are not used.
const fn pairs(channels: u8) -> [u8; 16] {
    let mut lanes = [0; 16];
    let mut k = 0;
    while k < 8 {
        lanes[2 * k] = (8 * (k / 4) + k % 4) as u8;
        lanes[2 * k + 1] = lanes[2 * k] + channels;
        k += 1;
    }
    lanes
}

/// The same 16 bytes in both halves of a register.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn twice(bytes: [u8; 16]) -> __m256i {
    // SAFETY: sixteen bytes to read.
    _mm256_broadcastsi128_si256(unsafe { _mm_loadu_si128(bytes.as_ptr().cast()) })
}

/// Four `u64` lanes of a chunk from `i` on.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn four(lanes: &[u64; CHUNK], i: usize) -> __m256i {
    let lanes: &[u64; 4] = lanes[i..].first_chunk().expect("chunks hold whole groups");
    // SAFETY: four `u64` to read.
    unsafe { _mm256_loadu_si256(lanes.as_ptr().cast()) }
}

/// Eight `u32` lanes of a chunk from `i` on.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn eight(lanes: &[u32], i: usize) -> __m256i {
    let lanes: &[u32; LANES] = lanes[i..].first_chunk().expect("chunks hold whole groups");
    // SAFETY: eight `u32` to read.
    unsafe { _mm256_loadu_si256(lanes.as_ptr().cast()) }
}

/// `256 * left + (right - left) * fx` of one row of four pixels, four channels each.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn across<const C: usize>(both: __m256i, fx: __m256i) -> __m256i {
    let pair = _mm256_shuffle_epi8(both, twice(pairs(C as u8)));
    // `right - left`: the bytes of a lane times 1 and -1, added up.
    let step = _mm256_maddubs_epi16(pair, _mm256_set1_epi16(0x01ff));
    // The shift drops the right neighbour. Every step wraps; the result is in `0..=255 * 256`.
    _mm256_add_epi16(_mm256_slli_epi16::<8>(pair), _mm256_mullo_epi16(step, fx))
}

/// `((top * (4096 - fy) + bottom * fy) >> 16) + 8 >> 4` of four pixels; `first` and `second` hold the two 16-bit
/// weights of the lower and of the upper pixel of each half, in all four of its 32-bit lanes.
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn between(top: __m256i, bottom: __m256i, first: __m256i, second: __m256i) -> __m256i {
    // `madd` takes signed lanes: the values are moved down by 32768, and since the two weights add up to 4096 the
    // sum is put right by adding `32768 * 4096`, along with the half of the last rounding.
    let bias = _mm256_set1_epi16(i16::MIN);
    let (top, bottom) = (_mm256_xor_si256(top, bias), _mm256_xor_si256(bottom, bias));
    let round = _mm256_set1_epi32((1 << 27) + (8 << 16));
    let blend = |pairs: __m256i, weights: __m256i| {
        _mm256_srli_epi32::<20>(_mm256_add_epi32(_mm256_madd_epi16(pairs, weights), round))
    };
    _mm256_packs_epi32(
        blend(_mm256_unpacklo_epi16(top, bottom), first),
        blend(_mm256_unpackhi_epi16(top, bottom), second),
    )
}

/// Collects the two rows of neighbours of the first `n` located pixels (in whole groups of eight) into `near`:
/// the eight bytes from each pixel and from `picture.down` bytes further on. A pixel outside the source takes
/// those of the first pixel of the picture, which its blend does not keep.
///
/// The loads are a pass of their own, before any arithmetic: a group that is blended as soon as it is loaded
/// keeps the processor from starting the loads of the next groups, and a warp that turns the picture misses the
/// cache on almost every one of them. Loading into registers and collecting in an array were measured against
/// each other on the hosted x86_64 runners (EPYC 7763 and 9V74, `remap` of 1920x1080 and 3840x2160): this pass
/// took 5 to 14 percent less time on one thread and 14 to 20 percent less on all of them.
#[inline]
#[target_feature(enable = "avx2")]
fn gather<const C: usize>(
    picture: Picture,
    located: Located,
    n: usize,
    (near, step): (&mut Near, isize),
) {
    // `pixel * C < whole` for every pixel; neither side is above `i32::MAX`, see `takes`.
    let limit = _mm256_set1_epi32(picture.whole.div_ceil(C) as i32);
    let width = _mm256_set1_epi32(picture.width as i32);
    // The offsets of the whole chunk first, and whether all of them are far from the end of the picture: the
    // loads then go from memory to memory, with nothing to decide for a group.
    let mut offsets = [0u32; CHUNK];
    let mut far = _mm256_set1_epi32(-1);
    // Whole groups, as `mix` takes them: the lanes after the last pixel hold a pixel that was located earlier,
    // in this chunk or in one before it, or the first pixel of the picture.
    let n = n.next_multiple_of(LANES);
    for (i, group) in offsets[..n]
        .as_chunks_mut::<LANES>()
        .0
        .iter_mut()
        .enumerate()
    {
        let row = eight(located.row, i * LANES);
        let outside = _mm256_cmpeq_epi32(row, _mm256_set1_epi32(-1));
        // Offsets fit 32 bits: `takes` is asked of the picture before this kernel is chosen.
        let column = eight(located.column, i * LANES);
        let pixels = _mm256_add_epi32(_mm256_mullo_epi32(row, width), column);
        let pixels = _mm256_andnot_si256(outside, pixels);
        // SAFETY: eight `u32` to write.
        unsafe { _mm256_storeu_si256(group.as_mut_ptr().cast(), pixels) };
        far = _mm256_and_si256(far, _mm256_cmpgt_epi32(limit, pixels));
    }
    let whole = _mm256_testc_si256(far, _mm256_set1_epi32(-1)) == 1;
    let start = picture.bytes.as_ptr();
    let [top, bottom] = near;
    let rows_of = top.as_chunks_mut::<LANES>().0.iter_mut();
    let rows_of = rows_of.zip(bottom.as_chunks_mut::<LANES>().0);
    let groups = offsets[..n].as_chunks::<LANES>().0.iter();
    for (i, (group, (top, bottom))) in groups.zip(rows_of).enumerate() {
        for (pixel, (top, bottom)) in group.iter().zip(top.iter_mut().zip(bottom)) {
            let at = *pixel as usize * C;
            (*top, *bottom) = if whole {
                let eight = |from: usize| {
                    // SAFETY: every offset of the chunk is below `whole`, so eight bytes are inside the
                    // picture from it and from `down` bytes further on, see `Picture::new`.
                    unsafe { start.add(from).cast::<u64>().read_unaligned() }
                };
                (eight(at), eight(at + picture.down))
            } else {
                rows(picture, at)
            };
        }
        // Group by group, between the loads: all the lines of a chunk asked for at once were slower on a Xeon
        // 6975P-C (10 to 15 percent of a 3840x2160 `remap`).
        if step != 0 {
            ask_ahead::<C>(picture, &group[i % 2..], step);
        }
    }
}

/// Asks the processor for the two rows of neighbours `step` pixels after every other one of `pixels`, and for
/// the row below them: the lines a later row of the warp reads, see `Source::step_to`. Half of the pixels are
/// enough, the other half comes with the next group or the next row; asking for all of them was slower.
#[inline]
#[target_feature(enable = "avx2")]
// The prefetch is an unsafe function for some of the toolchains this builds with, and a safe one for others.
#[allow(unused_unsafe)]
fn ask_ahead<const C: usize>(picture: Picture, pixels: &[u32], step: isize) {
    let start = picture.bytes.as_ptr();
    for pixel in pixels.iter().step_by(2) {
        let at = (*pixel as isize).wrapping_add(step).cast_unsigned();
        let lower = at.wrapping_mul(C).wrapping_add(picture.down);
        for line in [lower, lower.wrapping_add(picture.down)] {
            // SAFETY: a prefetch reads nothing, wherever it points.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(start.wrapping_add(line).cast()) };
        }
    }
}

/// Eight blended pixels, four bytes each, from their neighbours and their weights of the right and lower
/// neighbours. Each pixel has lanes of its own, so one whose weights are not those of a position inside the
/// source (`fy` above 4096) comes out as some value and leaves the others as they are.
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
        let (first, second) = (
            _mm256_shuffle_epi32::<0x00>(fy),
            _mm256_shuffle_epi32::<0x55>(fy),
        );
        between(across::<C>(top, fx), across::<C>(bottom, fx), first, second)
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

/// Writes the pixels of `group`, four bytes each, as `C`-channel pixels from the start of `out`, as many as it
/// holds: in whole registers where there is room (the next pixels overwrite the excess).
#[inline]
#[target_feature(enable = "avx2")]
pub(super) fn store<const C: usize>(out: &mut [MaybeUninit<u8>], group: __m256i) {
    // The first `C` bytes of each of the four pixels of a half, side by side.
    let kept: [u8; 16] = std::array::from_fn(|k| (k + k / C * (4 - C)) as u8);
    // The identity with four channels.
    let packed = _mm256_shuffle_epi8(group, twice(kept));
    // Where the second half goes, and the bytes a whole write of both covers.
    let (second, len) = (4 * C, 4 * C + 16);
    let write = |to: &mut [MaybeUninit<u8>]| {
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
        let mut end = [MaybeUninit::new(0u8); 32];
        write(&mut end);
        let n = out.len().min(LANES * C);
        out[..n].copy_from_slice(&end[..n]);
    }
}

/// Blends the first `out.len() / C` located pixels into `out`; `C` is 3 or 4. `near` is scratch space.
#[target_feature(enable = "avx2")]
pub(super) fn blend<const C: usize>(
    picture: Picture,
    located: Located,
    (near, step): (&mut Near, isize),
    out: &mut [MaybeUninit<u8>],
) {
    let n = out.len() / C;
    gather::<C>(picture, located, n, (near, step));
    for i in (0..n).step_by(LANES) {
        let outside = _mm256_cmpeq_epi32(eight(located.row, i), _mm256_set1_epi32(-1));
        let top = [four(&near[0], i), four(&near[0], i + 4)];
        let bottom = [four(&near[1], i), four(&near[1], i + 4)];
        let pixels = mix::<C>((top, bottom), eight(located.fx, i), eight(located.fy, i));
        // The pixels past those asked for are of no use: they were located earlier, or never.
        store::<C>(&mut out[i * C..], _mm256_andnot_si256(outside, pixels));
    }
}
