//! Fixed-point bilinear sampling shared by the warps and `remap`.
//!
//! A destination row is processed in chunks of [`CHUNK`] pixels in three passes, so that two of them run on
//! vectors:
//!
//! 1. `locate` turns each source position (`f32`) into its top-left source pixel and two fixed-point
//!    fractions. It has no data-dependent memory access, so it compiles to vector code.
//! 2. `blend` gathers the four neighbours of every pixel (scalar loads), then blends them channel by channel
//!    across the chunk with integer weights (vector code again).
//!
//! A position is inside the source when `0 <= u <= width - 1` and `0 <= v <= height - 1`, tested on the
//! `f32` value; other destination pixels are written as zero (they blend four zero neighbours). Rows of an
//! affine warp skip those pixels altogether, see [`Source::inside_span`].
//!
//! Precision: the column fraction has [`X_BITS`] = 8 bits, so the horizontal blend runs in 16-bit lanes with
//! 8-bit weights; the row fraction has [`Y_BITS`] = 12 bits, blended in 32-bit lanes. Rounding the position
//! moves it by at most 1/512 pixel across and 1/8192 pixel down, which changes the exact blend by at most
//! `255 / 512 + 255 / 8192`; dropping the low 16 bits of the vertical blend before the final rounding costs
//! less than 1/16. The total stays under 0.6 of a level, so every channel is within one level of the same
//! bilinear blend computed in `f32`.

#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
use super::simd;
use std::ops::Range;

/// Fractional bits of a source column: 1/256 pixel.
const X_BITS: u32 = 8;
/// Fractional bits of a source row: 1/4096 pixel.
const Y_BITS: u32 = 12;
/// Row marking a destination pixel outside the source.
const OUTSIDE: u32 = u32::MAX;
/// Destination pixels located in one go.
pub(crate) const CHUNK: usize = 64;
/// `0.0, 1.0, ... CHUNK - 1`: the column of each pixel of a chunk, ready in `f32`.
const LANES: [f32; CHUNK] = {
    let mut lanes = [0.0; CHUNK];
    let mut i = 0;
    while i < CHUNK {
        lanes[i] = i as f32;
        i += 1;
    }
    lanes
};

/// A rounded position in fixed point as `u32`: negative values and NaN give 0.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn fixed(x: f32) -> u32 {
    x as u32
}

/// A rounded position in fixed point as `u32`: negative values and NaN give 0.
///
/// x86_64 has no unsigned conversion before AVX-512 and the saturating cast is not vectorized there (16 conversions
/// with their range checks for every eight pixels), so this one goes through `i32`, in two halves of the range. It
/// differs from `x as u32` only from 2^32 up, a position no picture of fewer than a million rows has inside it.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fixed(x: f32) -> u32 {
    const HALF: f32 = 2_147_483_648.0;
    /// The largest `f32` below 2^32.
    const MOST: f32 = 4_294_967_040.0;
    // Not `clamp`, which would keep NaN.
    let x = if x > 0.0 { x.min(MOST) } else { 0.0 };
    let high = x >= HALF;
    let low = if high { x - HALF } else { x };
    // SAFETY: `low` is not NaN and lies in `0.0..=MOST - HALF`, which `i32` holds.
    let low = unsafe { low.to_int_unchecked::<i32>() };
    low.cast_unsigned() | (u32::from(high) << 31)
}

/// The source picture as the sampler reads it.
pub(crate) struct Source<'a, const C: usize> {
    pixels: &'a [[u8; C]],
    /// Pixels per row.
    width: usize,
    /// Largest position inside the picture, `(width - 1, height - 1)`.
    limit: (f32, f32),
    /// Largest top-left neighbour: one before the last column and row, or 0 for a one-pixel side.
    last: (u32, u32),
    /// Steps in pixels to the right and to the lower neighbour (zero for a one-pixel side).
    step: (usize, usize),
}

impl<'a, const C: usize> Source<'a, C> {
    /// `data` holds `width x height` pixels of `C` bytes; both sides must be non-zero.
    pub(crate) fn new(data: &'a [u8], (width, height): (usize, usize)) -> Self {
        let (right, down) = (usize::from(width > 1), usize::from(height > 1));
        Self {
            pixels: data.as_chunks::<C>().0,
            width,
            limit: ((width - 1) as f32, (height - 1) as f32),
            last: ((width - 1 - right) as u32, (height - 1 - down) as u32),
            step: (right, down * width),
        }
    }

    /// The picture as the vector kernels read it.
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    #[inline(always)]
    fn picture(&self) -> simd::Picture<'a> {
        simd::Picture::new(self.pixels.as_flattened(), self.width, self.step.1 * C)
    }

    /// Whether every one of `positions` lies at least one pixel inside the picture.
    #[inline(always)]
    pub(crate) fn well_inside(&self, positions: [(f32, f32); 2]) -> bool {
        let (right, bottom) = (self.limit.0 - 1.0, self.limit.1 - 1.0);
        positions
            .iter()
            .all(|&(u, v)| (u >= 1.0) & (v >= 1.0) & (u <= right) & (v <= bottom))
    }

    /// Whether any of `positions` is inside the picture.
    #[inline(always)]
    pub(crate) fn reads_any(&self, positions: &[(f32, f32)]) -> bool {
        let (right, bottom) = self.limit;
        // `&` and `|` without short cuts, so that the loop runs on vectors.
        positions.iter().fold(false, |any, &(u, v)| {
            any | ((u >= 0.0) & (v >= 0.0) & (u <= right) & (v <= bottom))
        })
    }

    /// The columns of `0..n` whose position is inside the source, for positions whose two coordinates each
    /// only rise or only fall along the row (as `(u + du * x) * inverse` does, rounding included). Each of
    /// the four borders then cuts the row once, so a search finds it without visiting the row; it starts
    /// where a straight line through the two ends of the row crosses the border.
    pub(crate) fn inside_span(
        &self,
        n: usize,
        position: impl Fn(f32) -> (f32, f32),
    ) -> Range<usize> {
        let at = |x: usize| position(x as f32);
        let last = n.saturating_sub(1);
        let (start, end) = (at(0), at(last));
        let columns = last as f32;
        let across = columns / (end.0 - start.0);
        let down = columns / (end.1 - start.1);
        let (right, bottom) = self.limit;
        let borders = [
            true_span(n, -start.0 * across, |x| at(x).0 >= 0.0),
            true_span(n, (right - start.0) * across, |x| at(x).0 <= right),
            true_span(n, -start.1 * down, |x| at(x).1 >= 0.0),
            true_span(n, (bottom - start.1) * down, |x| at(x).1 <= bottom),
        ];
        let span = borders
            .into_iter()
            .fold(0..n, |a, b| a.start.max(b.start)..a.end.min(b.end));
        span.start.min(span.end)..span.end
    }
}

/// The indices of `0..n` for which `holds`, which changes value at most once over them. The change is looked
/// for next to `guess` first; a wrong guess (any value, NaN included) only costs a longer search.
fn true_span(n: usize, guess: f32, holds: impl Fn(usize) -> bool) -> Range<usize> {
    let first = n > 0 && holds(0);
    let near = (guess as usize).min(n);
    let (below, above) = (near.saturating_sub(2), near.saturating_add(2));
    // Each end of the window is kept only where it is on the expected side of the change.
    let mut low = Some(below)
        .filter(|&x| x < n && holds(x) == first)
        .unwrap_or(0);
    let mut high = Some(above)
        .filter(|&x| x < n && holds(x) != first)
        .unwrap_or(n);
    while low < high {
        let middle = low + (high - low) / 2;
        if holds(middle) == first {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if first { 0..low } else { low..n }
}

/// Scratch space for one chunk of `C`-channel destination pixels.
pub(crate) struct Taps<const C: usize> {
    /// Column of the top-left neighbour.
    column: [u32; CHUNK],
    /// Row of the top-left neighbour, or [`OUTSIDE`].
    row: [u32; CHUNK],
    /// Weight of the right neighbours, `0..=1 << X_BITS` (32-bit lanes keep `locate` free of narrowing).
    fx: [u32; CHUNK],
    /// Weight of the lower neighbours, `0..=1 << Y_BITS`.
    fy: [u32; CHUNK],
    /// The neighbours of each pixel: top-left, top-right, bottom-left, bottom-right.
    corners: [[[u8; C]; CHUNK]; 4],
}

impl<const C: usize> Taps<C> {
    pub(crate) const fn new() -> Self {
        Self {
            column: [0; CHUNK],
            row: [0; CHUNK],
            fx: [0; CHUNK],
            fy: [0; CHUNK],
            corners: [[[0; C]; CHUNK]; 4],
        }
    }

    /// Locates the first `n` pixels of a chunk, pixel `i` at source position `position(i, i as f32)`.
    #[inline(always)]
    pub(crate) fn locate<const INSIDE: bool>(
        &mut self,
        source: &Source<C>,
        n: usize,
        position: impl Fn(usize, f32) -> (f32, f32),
    ) {
        let (sx, sy) = ((1u32 << X_BITS) as f32, (1u32 << Y_BITS) as f32);
        let lanes = LANES[..n].iter().enumerate();
        let pixels = lanes.zip(&mut self.column).zip(&mut self.row);
        let weights = self.fx.iter_mut().zip(&mut self.fy);
        for ((((i, lane), column), row), (fx, fy)) in pixels.zip(weights) {
            let (u, v) = position(i, *lane);
            // `&` rather than `&&`: no branches, so the loop stays on vectors.
            let inside =
                INSIDE || (u >= 0.0) & (v >= 0.0) & (u <= source.limit.0) & (v <= source.limit.1);
            let (xi, yi) = (fixed((u * sx).round()), fixed((v * sy).round()));
            let (x0, y0) = (
                (xi >> X_BITS).min(source.last.0),
                (yi >> Y_BITS).min(source.last.1),
            );
            *column = x0;
            *row = if inside { y0 } else { OUTSIDE };
            *fx = xi.wrapping_sub(x0 << X_BITS);
            *fy = yi.wrapping_sub(y0 << Y_BITS);
        }
    }

    /// Locates a chunk of pixels at the source `positions` of a map, and says whether any is inside the source;
    /// where none is, nothing need be located or blended.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn locate_map(&mut self, source: &Source<C>, positions: &[(f32, f32)]) -> bool {
        let bounds = simd::Bounds {
            limit: source.limit,
            last: source.last,
        };
        let located = simd::LocatedMut {
            column: &mut self.column,
            row: &mut self.row,
            fx: &mut self.fx,
            fy: &mut self.fy,
        };
        let bytes = source.pixels.len() * C;
        // The fallback on one line: it is compiled, and not run, where the vector kernel takes the picture.
        let found = simd::locate(bytes, bounds, positions, located);
        found.unwrap_or_else(|| self.locate_each(source, positions))
    }

    /// Locates a chunk of pixels at the source `positions` of a map, and says whether any is inside the source.
    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn locate_map(&mut self, source: &Source<C>, positions: &[(f32, f32)]) -> bool {
        self.locate_each(source, positions)
    }

    /// [`Taps::locate_map`] in plain Rust.
    #[inline(always)]
    fn locate_each(&mut self, source: &Source<C>, positions: &[(f32, f32)]) -> bool {
        // Telling that a chunk reads nothing takes four comparisons a pixel, locating it several times that.
        let any = source.reads_any(positions);
        any.then(|| self.locate::<false>(source, positions.len(), |i, _| positions[i]));
        any
    }

    /// Whether any of the first `n` located pixels is inside the source; where none is, there is nothing to blend.
    #[inline(always)]
    pub(crate) fn any_inside(&self, n: usize) -> bool {
        // `OUTSIDE` is all ones, so the rows and together to it only when every one of them is it.
        self.row[..n].iter().fold(OUTSIDE, |all, row| all & row) != OUTSIDE
    }

    /// Gathers the four neighbours of the first `n` located pixels.
    #[inline(always)]
    fn gather(&mut self, source: &Source<C>, n: usize) {
        let [c00, c10, c01, c11] = &mut self.corners;
        let corners = c00[..n]
            .iter_mut()
            .zip(&mut c10[..n])
            .zip(c01.iter_mut().zip(c11));
        let (right, down) = source.step;
        let span = down + right + 1;
        for ((((p00, p10), (p01, p11)), column), row) in corners.zip(&self.column).zip(&self.row) {
            if *row == OUTSIDE {
                (*p00, *p10, *p01, *p11) = ([0; C], [0; C], [0; C], [0; C]);
                continue;
            }
            let i = *row as usize * source.width + *column as usize;
            let window = &source.pixels[i..][..span];
            (*p00, *p10, *p01, *p11) = (window[0], window[right], window[down], window[span - 1]);
        }
    }

    /// Blends the located pixels into `out` (`C` bytes per pixel, as many pixels as were located). Colour
    /// pictures take the vector kernel where there is one; it equals [`Taps::blend_portable`] on every byte.
    #[inline(always)]
    pub(crate) fn blend(&mut self, source: &Source<C>, out: &mut [u8]) {
        // One line each: coverage counts a generic function by its best instantiation, not by their union.
        (!self.blend_vector(source, out)).then(|| self.blend_portable(source, out));
    }

    /// Blends with the vector kernel if there is one for `C` channels, and says whether there was.
    #[cfg(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    ))]
    #[inline(always)]
    fn blend_vector(&self, source: &Source<C>, out: &mut [u8]) -> bool {
        (C == 3 || C == 4) && {
            let located = simd::Located {
                column: &self.column,
                row: &self.row,
                fx: &self.fx,
                fy: &self.fy,
            };
            simd::blend::<C>(source.picture(), located, out)
        }
    }

    /// There is no vector kernel for this target.
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    #[inline(always)]
    fn blend_vector(&self, _: &Source<C>, _: &mut [u8]) -> bool {
        false
    }

    /// [`Taps::blend`] in plain Rust.
    #[inline(always)]
    fn blend_portable(&mut self, source: &Source<C>, out: &mut [u8]) {
        self.gather(source, out.len() / C);
        let [c00, c10, c01, c11] = &self.corners;
        let pixels = out.as_chunks_mut::<C>().0.iter_mut();
        let corners = c00.iter().zip(c10).zip(c01.iter().zip(c11));
        let weights = self.fx.iter().zip(&self.fy);
        for ((pixel, ((p00, p10), (p01, p11))), (fx, fy)) in pixels.zip(corners).zip(weights) {
            let fx = *fx as u16;
            let (fy, gy) = (*fy as u16, (1u16 << Y_BITS).wrapping_sub(*fy as u16));
            let (fy, gy) = (u32::from(fy), u32::from(gy));
            for c in 0..C {
                let lerp = |a: u8, b: u8| {
                    (u16::from(a) << X_BITS)
                        .wrapping_add(u16::from(b) * fx)
                        .wrapping_sub(u16::from(a) * fx)
                };
                let (top, bottom) = (lerp(p00[c], p10[c]), lerp(p01[c], p11[c]));
                let value = (u32::from(top) * gy + u32::from(bottom) * fy) >> 16;
                pixel[c] = ((value as u16 + 8) >> 4) as u8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    #[test]
    fn the_change_is_found_wherever_the_guess_points() {
        for n in 0..12 {
            for change in 0..=n {
                for guess in [f32::NAN, f32::NEG_INFINITY, f32::INFINITY, -3.0]
                    .into_iter()
                    .chain((0..16).map(|g| g as f32))
                {
                    let rising = true_span(n, guess, |x| x >= change);
                    let falling = true_span(n, guess, |x| x < change);
                    assert_eq!(rising.len(), n - change, "n {n}, change {change}, {guess}");
                    assert_eq!(falling.len(), change, "n {n}, change {change}, {guess}");
                    assert!(rising.is_empty() || rising.end == n);
                    assert!(falling.is_empty() || falling.start == 0);
                }
            }
        }
    }

    #[rstest]
    #[case::all(1.0, 0.0, 0..10)]
    #[case::starts_inside(1.0, 4.0, 0..6)]
    #[case::enters(1.0, -3.0, 3..10)]
    #[case::descending(-1.0, 6.0, 0..7)]
    #[case::enters_descending(-1.0, 12.0, 3..10)]
    #[case::beyond(1.0, 20.0, 10..10)]
    #[case::before(1.0, -20.0, 10..10)]
    #[case::not_a_number(f32::NAN, 0.0, 10..10)]
    fn the_inside_span_holds_the_columns_whose_position_is_in_the_source(
        #[case] du: f32,
        #[case] u: f32,
        #[case] want: std::ops::Range<usize>,
    ) {
        let pixels = [0u8; 10 * 3];
        let source = Source::<1>::new(&pixels, (10, 3));
        let span = source.inside_span(10, |x| (u + du * x, 1.0));
        assert_eq!(span.len(), want.len());
        assert!(want.is_empty() || span == want);
    }

    /// Every position of a `width` x `height` picture in eighths of a pixel, from one pixel outside on each
    /// side, blended by both kernels.
    fn both_blends<const C: usize>((width, height): (usize, usize)) {
        let data: Vec<u8> = (0..width * height * C)
            .map(|i| (i.wrapping_mul(167) >> 3) as u8 ^ i as u8)
            .collect();
        let source = Source::<C>::new(&data, (width, height));
        let positions: Vec<(f32, f32)> = (0..(height + 2) * 8)
            .flat_map(|v| (0..(width + 2) * 8).map(move |u| (u, v)))
            .map(|(u, v)| (u as f32 / 8.0 - 1.0, v as f32 / 8.0 - 1.0))
            .collect();
        let mut taps = Taps::<C>::new();
        for (k, chunk) in positions.chunks(CHUNK - 1).enumerate() {
            // Every chunk length from 1 up, so that odd lengths and the very end of the output are covered.
            for n in [chunk.len(), k % chunk.len() + 1] {
                taps.locate::<false>(&source, n, |i, _| chunk[i]);
                let (mut got, mut want) = (vec![1u8; n * C], vec![2u8; n * C]);
                taps.blend(&source, &mut got);
                taps.blend_portable(&source, &mut want);
                assert_eq!(got, want, "{width}x{height}, chunk {k}, {n} pixels");
            }
        }
    }

    #[rstest]
    #[case::not_a_number(f32::NAN)]
    #[case::minus_infinity(f32::NEG_INFINITY)]
    #[case::negative(-3.0)]
    #[case::zero(0.0)]
    #[case::small(4097.0)]
    #[case::below_half(2_147_483_520.0)]
    #[case::half(2_147_483_648.0)]
    #[case::above_half(3_000_000_000.0)]
    #[case::most(4_294_967_040.0)]
    fn a_fixed_position_is_the_saturating_cast(#[case] x: f32) {
        assert_eq!(fixed(x), x as u32);
    }

    /// What the two ways of locating a chunk make of `positions`: whether any reads the source, and each pixel
    /// that does.
    fn both_locates(size: (usize, usize), positions: &[(f32, f32)]) {
        let data = vec![0u8; size.0 * size.1 * 3];
        let source = Source::<3>::new(&data, size);
        let (mut got, mut want) = (Taps::<3>::new(), Taps::<3>::new());
        let any = want.locate_each(&source, positions);
        assert_eq!(got.locate_map(&source, positions), any, "{positions:?}");
        let read = |taps: &Taps<3>, i: usize| {
            (taps.row[i] != OUTSIDE).then(|| (taps.column[i], taps.row[i], taps.fx[i], taps.fy[i]))
        };
        for (i, position) in positions.iter().enumerate() {
            let wanted = any.then(|| read(&want, i)).flatten();
            assert_eq!(any.then(|| read(&got, i)).flatten(), wanted, "{position:?}");
        }
    }

    #[rstest]
    #[case((1, 1))]
    #[case((1, 7))]
    #[case((7, 1))]
    #[case((19, 11))]
    fn a_map_is_located_as_in_plain_rust(#[case] (width, height): (usize, usize)) {
        let odd = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            1e30,
            -0.0,
            -1e-9,
        ];
        let (right, bottom) = ((width - 1) as f32, (height - 1) as f32);
        // Steps of half a fixed-point unit, where rounding is at a tie.
        let positions: Vec<(f32, f32)> = (0..600)
            .map(|i| {
                let step = (i % 9) as f32 - 4.0;
                match i % 7 {
                    0 => (odd[i / 7 % odd.len()], 0.0),
                    1 => (0.0, odd[i / 7 % odd.len()]),
                    2 => (right + step / 512.0, bottom),
                    3 => (right, bottom + step / 8192.0),
                    4 => (step / 512.0, step / 8192.0),
                    _ => (
                        (i % (width * 512 + 1)) as f32 / 512.0,
                        (i * 31 % (height * 8192 + 1)) as f32 / 8192.0,
                    ),
                }
            })
            .collect();
        for chunk in positions.chunks(CHUNK).chain(positions.chunks(13)) {
            both_locates((width, height), chunk);
        }
        both_locates((width, height), &[(-1.0, -1.0); 20]);
    }

    #[test]
    fn colour_chunks_take_the_vector_kernel_where_the_cpu_has_one() {
        #[cfg(target_arch = "x86_64")]
        let wanted = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let wanted = cfg!(all(target_arch = "aarch64", target_feature = "neon"));
        let data = [7u8; 4 * 4 * 4];
        let source = Source::<4>::new(&data, (4, 4));
        let mut taps = Taps::<4>::new();
        taps.locate::<false>(&source, 4, |_, x| (x, 1.0));
        assert_eq!(taps.blend_vector(&source, &mut [0; 16]), wanted);
    }

    #[rstest]
    #[case((1, 1))]
    #[case((1, 7))]
    #[case((7, 1))]
    #[case((2, 2))]
    #[case((3, 2))]
    #[case((19, 11))]
    fn the_vector_blend_equals_the_portable_one(#[case] size: (usize, usize)) {
        both_blends::<3>(size);
        both_blends::<4>(size);
    }
}
