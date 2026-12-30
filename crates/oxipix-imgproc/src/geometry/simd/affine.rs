//! The AVX2 kernel of affine rows: the ends of a row, and the row located, loaded and blended chunk by chunk.

use super::avx2::{LANES, across, between, eight, store, twice};
use super::{Line, Near, Picture, rows};
use crate::geometry::bilinear::{CHUNK, true_span};
use std::arch::x86_64::{
    __m128i, __m256, __m256i, _CMP_GE_OQ, _CMP_LE_OQ, _mm_loadl_epi64, _mm_unpacklo_epi64,
    _mm256_add_epi32, _mm256_add_ps, _mm256_and_si256, _mm256_castsi128_si256, _mm256_cmp_ps,
    _mm256_cmpgt_epi32, _mm256_cvttps_epi32, _mm256_inserti128_si256, _mm256_loadu_ps,
    _mm256_max_ps, _mm256_min_epu32, _mm256_min_ps, _mm256_movemask_ps, _mm256_mul_ps,
    _mm256_mullo_epi32, _mm256_or_si256, _mm256_packus_epi16, _mm256_set1_epi32, _mm256_set1_ps,
    _mm256_setr_ps, _mm256_setzero_ps, _mm256_shuffle_epi8, _mm256_shuffle_epi32,
    _mm256_slli_epi32, _mm256_srli_epi32, _mm256_storeu_si256, _mm256_sub_epi32,
    _mm256_testc_si256,
};
use std::mem::MaybeUninit;
use std::ops::Range;

/// `position * scale` in fixed point rounded to the nearest step: `fixed_near` of `bilinear`, eight at a time.
#[inline]
#[target_feature(enable = "avx2")]
fn steps(position: __m256, scale: f32) -> __m256i {
    let x = _mm256_add_ps(
        _mm256_mul_ps(position, _mm256_set1_ps(scale)),
        _mm256_set1_ps(0.499_999_97),
    );
    // The largest `f32` below 2^31. `max` gives its second operand for a value that is not a number: zero.
    let x = _mm256_min_ps(
        _mm256_max_ps(x, _mm256_setzero_ps()),
        _mm256_set1_ps(2_147_483_520.0),
    );
    _mm256_cvttps_epi32(x)
}

/// Blends a located chunk that has a pixel next to the end of the picture: bytes past the picture read as zero.
#[cold]
#[inline(never)]
#[target_feature(enable = "avx2")]
fn at_the_edge<const C: usize>(
    picture: Picture,
    (offsets, fx, fy): (&[u32; CHUNK], &[u32; CHUNK], &[u32; CHUNK]),
    (out, pixels): (&mut [MaybeUninit<u8>], usize),
) {
    let mut near = [[0u64; CHUNK]; 2];
    let groups = pixels.div_ceil(LANES);
    for (slot, pixel) in offsets[..groups * LANES].iter().enumerate() {
        let to = slot / LANES * LANES + PLACE[slot % LANES];
        (near[0][to], near[1][to]) = rows(picture, *pixel as usize * C);
    }
    blend_collected::<C>(&near, (fx, fy), (out, pixels));
}

/// What locates the pixels of an affine row.
struct Locator {
    limit: __m256i,
    width: __m256i,
    last: (__m256i, __m256i),
    u: __m256,
    v: __m256,
    du: __m256,
    dv: __m256,
    inverse: __m256,
}

/// `g * 8 + i` for the lanes of group `g` of a chunk.
static LANE_ROWS: [[f32; LANES]; CHUNK / LANES] = {
    let mut rows = [[0.0; LANES]; CHUNK / LANES];
    let mut k = 0;
    while k < CHUNK {
        rows[k / LANES][k % LANES] = k as f32;
        k += 1;
    }
    rows
};

impl Locator {
    #[inline]
    #[target_feature(enable = "avx2")]
    fn new<const C: usize>(picture: Picture, last: (u32, u32), line: Line) -> Self {
        Self {
            limit: _mm256_set1_epi32(picture.whole.div_ceil(C) as i32),
            width: _mm256_set1_epi32(picture.width as i32),
            last: (
                _mm256_set1_epi32(last.0.cast_signed()),
                _mm256_set1_epi32(last.1.cast_signed()),
            ),
            u: _mm256_set1_ps(line.u),
            v: _mm256_set1_ps(line.v),
            du: _mm256_set1_ps(line.du),
            dv: _mm256_set1_ps(line.dv),
            inverse: _mm256_set1_ps(line.inverse),
        }
    }

    /// Offsets in pixels, `fx` and `fy` of group `g` of the chunk whose first column is `first`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn group(&self, first: __m256, g: usize) -> (__m256i, __m256i, __m256i) {
        // SAFETY: eight `f32` to read.
        let lane = unsafe { _mm256_loadu_ps(LANE_ROWS[g].as_ptr()) };
        let x = _mm256_add_ps(first, lane);
        let at = |from: __m256, step: __m256| {
            _mm256_mul_ps(_mm256_add_ps(from, _mm256_mul_ps(step, x)), self.inverse)
        };
        let (xi, yi) = (
            steps(at(self.u, self.du), 256.0),
            steps(at(self.v, self.dv), 4096.0),
        );
        let x0 = _mm256_min_epu32(_mm256_srli_epi32::<8>(xi), self.last.0);
        let y0 = _mm256_min_epu32(_mm256_srli_epi32::<12>(yi), self.last.1);
        let fx = _mm256_sub_epi32(xi, _mm256_slli_epi32::<8>(x0));
        let fy = _mm256_sub_epi32(yi, _mm256_slli_epi32::<12>(y0));
        let pixels = _mm256_add_epi32(_mm256_mullo_epi32(y0, self.width), x0);
        (pixels, fx, fy)
    }
}

/// The eight bytes at pixels `at[order[..]]` from `base`, four pixels in a register, straight from the picture: a
/// register put together from parts that were written to memory first waits for them to get there.
///
/// # Safety
///
/// Eight bytes must be readable at each of the pixels.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn four_of<const C: usize>(
    base: *const u8,
    at: &[u32; LANES],
    order: [usize; 4],
) -> __m256i {
    let eight = |k: usize| -> __m128i {
        // SAFETY: eight bytes to read, says the caller.
        unsafe { _mm_loadl_epi64(base.add(at[order[k]] as usize * C).cast()) }
    };
    _mm256_inserti128_si256::<1>(
        _mm256_castsi128_si256(_mm_unpacklo_epi64(eight(0), eight(1))),
        _mm_unpacklo_epi64(eight(2), eight(3)),
    )
}

/// `mix` of `avx2` for pixels laid out as `0, 1, 4, 5` and `2, 3, 6, 7`: the weights of each register are in its own
/// halves of `fx` and `fy`, and the blended pixels come out in order.
#[inline]
#[target_feature(enable = "avx2")]
fn mix2<const C: usize>(
    (top, bottom): ([__m256i; 2], [__m256i; 2]),
    fx: __m256i,
    fy: __m256i,
) -> __m256i {
    let fy = _mm256_or_si256(
        _mm256_sub_epi32(_mm256_set1_epi32(4096), fy),
        _mm256_slli_epi32::<16>(fy),
    );
    let fx_low = _mm256_shuffle_epi8(fx, twice([0, 1, 0, 1, 0, 1, 0, 1, 4, 5, 4, 5, 4, 5, 4, 5]));
    let fx_high = _mm256_shuffle_epi8(
        fx,
        twice([8, 9, 8, 9, 8, 9, 8, 9, 12, 13, 12, 13, 12, 13, 12, 13]),
    );
    // `between` takes the weights of its two pixels from the first two lanes of each half.
    let half = |k: usize, fx: __m256i, fy: __m256i| {
        between(across::<C>(top[k], fx), across::<C>(bottom[k], fx), fy)
    };
    let low = half(0, fx_low, fy);
    let high = half(1, fx_high, _mm256_shuffle_epi32::<0xee>(fy));
    _mm256_packus_epi16(low, high)
}

/// The pixels of a group in the two registers [`mix2`] takes.
const ORDER: [[usize; 4]; 2] = [[0, 1, 4, 5], [2, 3, 6, 7]];

/// Fills `out`, the pixels of a destination row from column `start` on, from an affine `line` of positions all
/// of which are inside the picture, `n` of them; `last` is the largest top-left neighbour. `out` may be longer
/// than the `n` pixels: the bytes after them are then written too, with any value, up to seven pixels of them. Every byte is that of `locate` of
/// `bilinear` and `blend` of `avx2`.
///
/// A chunk is located first: offsets and weights only, with no row, column or test for the
/// outside. Then, without `near`, the neighbours of each group go from the picture straight into
/// registers and are blended; otherwise they are collected for the whole chunk first, as `gather` of `avx2` does. Locating
/// and loading in one go for each group, with no array at all, was measured too and took 18 to 59 percent more
/// time than the kernel of the chunks: each group is then one long chain from the position to the blend, and the
/// processor has few of them under way at a time.
#[target_feature(enable = "avx2")]
pub(super) fn along<const C: usize>(
    picture: Picture,
    last: (u32, u32),
    (line, start, n): (Line, usize, usize),
    mut near: Option<&mut Near>,
    out: &mut [MaybeUninit<u8>],
) {
    let locator = Locator::new::<C>(picture, last, line);
    let ones = _mm256_set1_epi32(-1);
    // Offsets and weights of a chunk are here, on the stack, and not in the scratch space of the warps: with
    // theirs, handed in by reference, the registers took 2 to 8 percent more time on the hosted x86_64 runners.
    // The collected neighbours are theirs: a kilobyte cleared for every chunk cost up to 10 percent.
    let (mut offsets, mut fx, mut fy) = ([0u32; CHUNK], [0u32; CHUNK], [0u32; CHUNK]);
    for k in 0..n.div_ceil(CHUNK) {
        // A chunk is given the rest of `out`, so that its last group is written as a whole wherever there is room.
        let chunk = (&mut out[k * CHUNK * C..], (n - k * CHUNK).min(CHUNK));
        // The column as `fill` of the warps counts it: the first of the chunk, and the place in the chunk.
        let first = _mm256_set1_ps((start + k * CHUNK) as f32);
        let groups = chunk.1.div_ceil(LANES);
        let mut far = ones;
        for g in 0..groups {
            let (pixels, wx, wy) = locator.group(first, g);
            far = _mm256_and_si256(far, _mm256_cmpgt_epi32(locator.limit, pixels));
            // SAFETY: eight `u32` to write in each: a chunk holds whole groups.
            unsafe {
                _mm256_storeu_si256(offsets[g * LANES..][..LANES].as_mut_ptr().cast(), pixels);
                _mm256_storeu_si256(fx[g * LANES..][..LANES].as_mut_ptr().cast(), wx);
                _mm256_storeu_si256(fy[g * LANES..][..LANES].as_mut_ptr().cast(), wy);
            }
        }
        let located = (&offsets, &fx, &fy);
        if _mm256_testc_si256(far, ones) != 1 {
            at_the_edge::<C>(picture, located, chunk);
        } else if let Some(near) = near.as_deref_mut() {
            // SAFETY: every offset of the chunk is below `picture.whole`.
            unsafe { collected::<C>(picture, located, near, chunk) };
        } else {
            // SAFETY: as above.
            unsafe { from_registers::<C>(picture, located, chunk) };
        }
    }
}

/// The pixels of a located chunk, in whole groups.
type Chunk<'a> = (&'a [u32; CHUNK], &'a [u32; CHUNK], &'a [u32; CHUNK]);

/// Blends a located chunk group by group, the neighbours of a group going from the picture straight into
/// registers.
///
/// # Safety
///
/// Every offset of the chunk must be below `picture.whole`: eight bytes are then inside the picture from it and
/// from `down` bytes further on, see `Picture::new`.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn from_registers<const C: usize>(
    picture: Picture,
    (offsets, fx, fy): Chunk,
    (out, pixels): (&mut [MaybeUninit<u8>], usize),
) {
    let top = picture.bytes.as_ptr();
    // SAFETY: `down` bytes on is inside the picture, says the caller.
    let bottom = unsafe { top.add(picture.down) };
    for i in (0..pixels).step_by(LANES) {
        let at: &[u32; LANES] = offsets[i..].first_chunk().expect("whole groups");
        // SAFETY: eight bytes to read at every pixel of both rows, says the caller.
        // Each register is named: an array built by a closure went through memory, and the kernel took two and
        // a half times as long.
        let rows = unsafe {
            (
                [
                    four_of::<C>(top, at, ORDER[0]),
                    four_of::<C>(top, at, ORDER[1]),
                ],
                [
                    four_of::<C>(bottom, at, ORDER[0]),
                    four_of::<C>(bottom, at, ORDER[1]),
                ],
            )
        };
        store::<C>(
            &mut out[i * C..],
            mix2::<C>(rows, eight(fx, i), eight(fy, i)),
        );
    }
}

/// Blends a located chunk after collecting the two rows of neighbours of all its groups, each pixel at its place
/// in the registers of its group.
///
/// # Safety
///
/// As [`from_registers`].
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn collected<const C: usize>(
    picture: Picture,
    (offsets, fx, fy): Chunk,
    near: &mut Near,
    (out, pixels): (&mut [MaybeUninit<u8>], usize),
) {
    let base = picture.bytes.as_ptr();
    for i in (0..pixels).step_by(LANES) {
        for (pixel, place) in PLACE.into_iter().enumerate() {
            let at = offsets[i + pixel] as usize * C;
            // SAFETY: eight bytes to read at the pixel in both rows, says the caller.
            unsafe {
                near[0][i + place] = base.add(at).cast::<u64>().read_unaligned();
                near[1][i + place] = base.add(at + picture.down).cast::<u64>().read_unaligned();
            }
        }
    }
    blend_collected::<C>(near, (fx, fy), (out, pixels));
}

/// Where each pixel of a group goes in the two registers [`mix2`] takes: the inverse of [`ORDER`].
const PLACE: [usize; LANES] = [0, 1, 4, 5, 2, 3, 6, 7];

/// Blends the pixels of a chunk whose neighbours were collected in `near`, in the order of [`mix2`].
#[inline]
#[target_feature(enable = "avx2")]
fn blend_collected<const C: usize>(
    near: &Near,
    (fx, fy): (&[u32; CHUNK], &[u32; CHUNK]),
    (out, pixels): (&mut [MaybeUninit<u8>], usize),
) {
    for i in (0..pixels).step_by(LANES) {
        let four = |row: usize, i: usize| {
            let lanes: &[u64; 4] = near[row][i..].first_chunk().expect("whole groups");
            // SAFETY: four `u64` to read.
            unsafe { std::arch::x86_64::_mm256_loadu_si256(lanes.as_ptr().cast()) }
        };
        let top = [four(0, i), four(0, i + 4)];
        let bottom = [four(1, i), four(1, i + 4)];
        store::<C>(
            &mut out[i * C..],
            mix2::<C>((top, bottom), eight(fx, i), eight(fy, i)),
        );
    }
}

/// Columns [`Side::change_near`] looks at around a guess.
const WINDOW: usize = 8;

/// One coordinate of the positions of a row, `(from + step * x) * inverse` for column `x`, and the bound it is
/// held against: at least zero when `most` is `None`, at most `most` otherwise.
#[derive(Clone, Copy)]
struct Side {
    from: f32,
    step: f32,
    inverse: f32,
    most: Option<f32>,
}

impl Side {
    /// Whether the coordinate of column `x` is within the bound.
    fn holds(self, x: usize) -> bool {
        let c = (self.from + self.step * x as f32) * self.inverse;
        self.most.map_or(c >= 0.0, |most| c <= most)
    }

    /// [`Side::holds`] of the eight columns from `column` on, one bit each.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn eight(self, column: usize) -> u32 {
        let lanes = _mm256_setr_ps(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0);
        let x = _mm256_add_ps(_mm256_set1_ps(column as f32), lanes);
        let c = _mm256_mul_ps(
            _mm256_add_ps(
                _mm256_set1_ps(self.from),
                _mm256_mul_ps(_mm256_set1_ps(self.step), x),
            ),
            _mm256_set1_ps(self.inverse),
        );
        let holds = match self.most {
            None => _mm256_cmp_ps::<_CMP_GE_OQ>(c, _mm256_setzero_ps()),
            Some(most) => _mm256_cmp_ps::<_CMP_LE_OQ>(c, _mm256_set1_ps(most)),
        };
        _mm256_movemask_ps(holds).cast_unsigned()
    }

    /// The first of `0..n` whose answer is not `first`, that of column 0, when it is one of the [`WINDOW`]
    /// columns around `guess`: `change_near` of `bilinear`, with the columns asked in one go. Columns are whole
    /// numbers in `f32` below 2^24; a longer row is left to the search.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn change_near(self, n: usize, guess: f32, first: bool) -> Option<usize> {
        let room = n.checked_sub(WINDOW).filter(|_| n <= 1 << 24)?;
        let column = (guess as usize).min(n).saturating_sub(WINDOW / 2).min(room);
        let holds = self.eight(column);
        let kept = if first { holds } else { !holds & 0xff };
        let inside = kept & 1 == 1 && kept >> (WINDOW - 1) == 0;
        inside.then(|| column + kept.trailing_ones() as usize)
    }

    /// The columns of `0..n` within the bound, which changes at most once along the row; `ends` says whether
    /// the first and the last column are within it.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn span(self, n: usize, guess: f32, (first, last): (bool, bool)) -> Range<usize> {
        if first == last {
            return if first { 0..n } else { n..n };
        }
        match self.change_near(n, guess, first) {
            Some(change) if first => 0..change,
            Some(change) => change..n,
            None => true_span(n, guess, |x| self.holds(x)),
        }
    }
}

/// `Source::inside_span` for the positions of `line` over columns `0..n`: the columns whose position is inside
/// a picture whose largest position is `limit`. The eight columns around the guess of where a border cuts the
/// row are asked in one go.
#[target_feature(enable = "avx2")]
pub(super) fn span(line: Line, n: usize, limit: (f32, f32)) -> Range<usize> {
    let last = n.saturating_sub(1);
    let side = |from: f32, step: f32, most: Option<f32>| Side {
        from,
        step,
        inverse: line.inverse,
        most,
    };
    let (right, bottom) = limit;
    let (left, far) = (
        side(line.u, line.du, None),
        side(line.u, line.du, Some(right)),
    );
    let (top, low) = (
        side(line.v, line.dv, None),
        side(line.v, line.dv, Some(bottom)),
    );
    let at = |from: f32, step: f32, x: usize| (from + step * x as f32) * line.inverse;
    let start = (at(line.u, line.du, 0), at(line.v, line.dv, 0));
    let end = (at(line.u, line.du, last), at(line.v, line.dv, last));
    let columns = last as f32;
    let across = columns / (end.0 - start.0);
    let down = columns / (end.1 - start.1);
    let ends = |side: Side| (side.holds(0), side.holds(last));
    let borders = [
        left.span(n, -start.0 * across, ends(left)),
        far.span(n, (right - start.0) * across, ends(far)),
        top.span(n, -start.1 * down, ends(top)),
        low.span(n, (bottom - start.1) * down, ends(low)),
    ];
    let span = borders
        .into_iter()
        .fold(0..n, |a, b| a.start.max(b.start)..a.end.min(b.end));
    span.start.min(span.end)..span.end
}
