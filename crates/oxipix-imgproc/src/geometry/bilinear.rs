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
//! The destination is a slice of [`Dest`]: on x86_64 the kernels write a new picture straight into memory that
//! was not cleared, so a destination byte is a `MaybeUninit<u8>` there. Elsewhere it is a plain byte.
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
/// Pixels the widest vector kernel blends in one step; [`CHUNK`] holds whole groups of them.
pub(crate) const GROUP: usize = 8;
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

/// A byte of the destination, which on x86_64 may not hold a value yet. The kernels only ever write it.
#[cfg(target_arch = "x86_64")]
pub(crate) type Dest = std::mem::MaybeUninit<u8>;

/// A byte of the destination.
#[cfg(not(target_arch = "x86_64"))]
pub(crate) type Dest = u8;

/// `value` as a destination byte.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) const fn dest(value: u8) -> Dest {
    Dest::new(value)
}

/// `value` as a destination byte.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub(crate) const fn dest(value: u8) -> Dest {
    value
}

/// The bytes of a picture as a destination for the kernels.
///
/// # Safety
///
/// Only values may be written through the result: the bytes stay initialised.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn as_dest(bytes: &mut [u8]) -> &mut [Dest] {
    // SAFETY: `MaybeUninit<u8>` has the layout of `u8`, and the caller writes nothing but values.
    unsafe { &mut *(std::ptr::from_mut(bytes) as *mut [Dest]) }
}

/// The bytes of a picture as a destination for the kernels.
///
/// # Safety
///
/// None here: the signature is that of the x86_64 build.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
pub(crate) unsafe fn as_dest(bytes: &mut [u8]) -> &mut [Dest] {
    bytes
}

/// A position in fixed point rounded to the nearest step, as `u32`: negative values and NaN give 0.
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn fixed(x: f32) -> u32 {
    x.round() as u32
}

/// A position in fixed point rounded to the nearest step, as `u32`: negative values and NaN give 0.
///
/// The same values as `x.round() as u32` in fewer vector instructions. The sum of `x` and the largest number below
/// one half, truncated, is `x` rounded. x86_64 has no unsigned conversion before AVX-512 and the saturating cast
/// is not vectorized there (16 conversions with their range checks for every eight pixels), so this one goes
/// through `i32`, in two halves of the range. It differs from the cast only from 2^32 up, a position no picture of
/// fewer than a million rows has inside it.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fixed(x: f32) -> u32 {
    const HALF: f32 = 2_147_483_648.0;
    /// The largest `f32` below 2^32.
    const MOST: f32 = 4_294_967_040.0;
    let x = x + 0.499_999_97;
    // Not `clamp`, which would keep NaN.
    let x = if x > 0.0 { x.min(MOST) } else { 0.0 };
    let high = x >= HALF;
    let low = if high { x - HALF } else { x };
    // SAFETY: `low` is not NaN and lies in `0.0..=MOST - HALF`, which `i32` holds.
    let low = unsafe { low.to_int_unchecked::<i32>() };
    low.cast_unsigned() | (u32::from(high) << 31)
}

/// [`fixed`] for the positions of a picture that is [`Source::near`], in a third of the instructions: one half of
/// the range is enough. A position of 2^31 steps or more, which no pixel inside such a picture has, gives the
/// largest step below 2^31, still beyond the last column and row.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn fixed_near(x: f32) -> u32 {
    /// The largest `f32` below 2^31.
    const MOST: f32 = 2_147_483_520.0;
    let x = x + 0.499_999_97;
    // Not `clamp`, which would keep NaN.
    let x = if x > 0.0 { x } else { 0.0 };
    let x = if x < MOST { x } else { MOST };
    // SAFETY: `x` is not NaN and lies in `0.0..=MOST`, which `i32` holds.
    unsafe { x.to_int_unchecked::<i32>() }.cast_unsigned()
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
    /// Whether the picture is too large for the caches to keep the rows a warp read a moment ago, see
    /// [`Source::step_to`].
    #[cfg(target_arch = "x86_64")]
    large: bool,
    /// Whether the AVX2 kernel blends this picture, see [`simd::takes`].
    #[cfg(target_arch = "x86_64")]
    wide: bool,
    /// Whether the picture is small enough for the caches next to the core to hold what a row reads, see
    /// [`SMALL`].
    #[cfg(target_arch = "x86_64")]
    small: bool,
    /// Whether every position inside the picture is below 2^31 fixed-point steps, with room to spare: at most
    /// 2^22 columns and 2^18 rows. [`fixed_near`] then locates its pixels.
    #[cfg(target_arch = "x86_64")]
    near: bool,
}

/// Bytes of a source from which `remap` asks for its source lines ahead of time on x86_64: more than the share
/// of the last cache a core can count on. Measured on hosted x86_64 runners (EPYC 7763, Xeon 8573C and 6975P-C),
/// the 33 MB of a 3840x2160 picture take up to 22 percent less time on one thread and between 4 percent more and
/// 17 percent less on all of them; the 8 MB of a 1920x1080 one take 1 to 10 percent more.
#[cfg(target_arch = "x86_64")]
const LARGE: usize = 1 << 24;

/// Bytes of a source below which the kernel of affine rows loads the neighbours of a group straight into
/// registers; from this size on it collects those of a whole chunk first, so that the loads of a chunk that miss
/// the caches are all under way before any of it is blended. Measured on hosted x86_64 runners against the
/// collecting kernel, `warp_affine` on one thread: 0.5 MB and 1.2 MB sources took 5 to 9 percent less time with
/// registers (EPYC 9V74 and 9V45, Xeon 6975P-C), a 33 MB one 15 percent more on the EPYC 9V74 (and 20 percent
/// less on the 9V45); an 8 MB one took 6 percent less on one thread of the EPYC, but 10 to 14 percent more on
/// four threads of the EPYC 9V74 and the Xeon.
#[cfg(target_arch = "x86_64")]
const SMALL: usize = 1 << 22;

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
            #[cfg(target_arch = "x86_64")]
            large: data.len() >= LARGE,
            #[cfg(target_arch = "x86_64")]
            wide: simd::takes(data.len(), (width, height)),
            #[cfg(target_arch = "x86_64")]
            small: data.len() < SMALL,
            #[cfg(target_arch = "x86_64")]
            near: (width <= 1 << 22) & (height <= 1 << 18),
        }
    }

    /// Whether every one of `positions` lies at least one pixel inside the picture.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    pub(crate) fn well_inside(&self, positions: [(f32, f32); 2]) -> bool {
        let (right, bottom) = (self.limit.0 - 1.0, self.limit.1 - 1.0);
        positions
            .iter()
            .all(|&(u, v)| (u >= 1.0) & (v >= 1.0) & (u <= right) & (v <= bottom))
    }

    /// The pixels from the top-left neighbour of `here` to that of `there`, the position the same column of a
    /// later row reads, or 0 when either is outside the picture, `there` is missing or the picture is not a
    /// large one. The neighbours of a chunk around `here` moved by this step are those the later row reads there,
    /// give or take a row: the AVX2 kernel asks the processor for them while it works on this row, because a
    /// warp that turns the picture reads a new line of it for almost every pixel, and no two of them are next to
    /// each other in memory.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn step_to(&self, here: (f32, f32), there: Option<&(f32, f32)>) -> isize {
        let pixel = |&(u, v): &(f32, f32)| {
            let inside = (u >= 0.0) & (v >= 0.0) & (u <= self.limit.0) & (v <= self.limit.1);
            (self.large && inside).then(|| (v as usize * self.width + u as usize) as isize)
        };
        there
            .and_then(pixel)
            .zip(pixel(&here))
            .map_or(0, |(there, here)| there - here)
    }

    /// [`Source::inside_span`] for the positions of `line`, which are those of `position`: on AVX2 the columns
    /// around each guess are asked eight at a time. Finding the ends of the rows took 10 percent of a 451x300
    /// `warp_affine` on one thread of a hosted EPYC 9V74 and 17 percent on a Xeon 6973P-C before.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn span_along(
        &self,
        n: usize,
        line: simd::Line,
        position: impl Fn(f32) -> (f32, f32),
    ) -> Range<usize> {
        // SAFETY: `wide` says that the processor has AVX2.
        let span = self
            .wide
            .then(|| unsafe { simd::span(line, n, self.limit) });
        span.unwrap_or_else(|| self.inside_span(n, position))
    }

    /// No step: only the AVX2 kernel asks for source lines ahead of time.
    #[cfg(not(target_arch = "x86_64"))]
    #[inline(always)]
    pub(crate) fn step_to(&self, _: (f32, f32), _: Option<&(f32, f32)>) -> isize {
        0
    }

    /// Whether any of `positions` is inside the picture.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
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
        // A border that both ends of the row are on the same side of does not cut it: nothing to look for.
        let left = (start.0 >= 0.0, end.0 >= 0.0);
        let far = (start.0 <= right, end.0 <= right);
        let top = (start.1 >= 0.0, end.1 >= 0.0);
        let low = (start.1 <= bottom, end.1 <= bottom);
        let borders = [
            span_between(n, -start.0 * across, left, |x| at(x).0 >= 0.0),
            span_between(n, (right - start.0) * across, far, |x| at(x).0 <= right),
            span_between(n, -start.1 * down, top, |x| at(x).1 >= 0.0),
            span_between(n, (bottom - start.1) * down, low, |x| at(x).1 <= bottom),
        ];
        let span = borders
            .into_iter()
            .fold(0..n, |a, b| a.start.max(b.start)..a.end.min(b.end));
        span.start.min(span.end)..span.end
    }
}

/// Indices [`change_near`] looks at.
const WINDOW: usize = 8;

/// The first of `0..n` for which `same` no longer holds, when it is one of the [`WINDOW`] indices around `near`
/// and `same` holds for the first of them: `same` holds up to some index and for none after it. All of them are
/// asked, without a branch between them: a search that halves its range takes fewer questions, but the processor
/// cannot tell which half comes next, and a good guess is rarely more than one index off.
#[inline(always)]
fn change_near(n: usize, near: usize, same: impl Fn(usize) -> bool) -> Option<usize> {
    let start = near.saturating_sub(WINDOW / 2).min(n.checked_sub(WINDOW)?);
    let kept = (0..WINDOW).fold(0u32, |kept, k| kept | (u32::from(same(start + k)) << k));
    let inside = kept & 1 == 1 && kept >> (WINDOW - 1) == 0;
    inside.then(|| start + kept.trailing_ones() as usize)
}

/// [`true_span`] where `ends` says whether `holds` for the first and for the last of `0..n`: when it says the
/// same of both there is no change to look for.
#[inline(always)]
fn span_between(
    n: usize,
    guess: f32,
    (first, last): (bool, bool),
    holds: impl Fn(usize) -> bool,
) -> Range<usize> {
    if first == last {
        return if first { 0..n } else { n..n };
    }
    true_span(n, guess, holds)
}

/// The indices of `0..n` for which `holds`, which changes value at most once over them. The change is looked
/// for next to `guess` first; a wrong guess (any value, NaN included) only costs a longer search.
pub(crate) fn true_span(n: usize, guess: f32, holds: impl Fn(usize) -> bool) -> Range<usize> {
    let first = n > 0 && holds(0);
    let near = (guess as usize).min(n);
    if let Some(change) = change_near(n, near, |x| holds(x) == first) {
        return if first { 0..change } else { change..n };
    }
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

/// The source and the located pixels of `$taps` as the vector kernels take them.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
macro_rules! vector_inputs {
    ($taps:ident, $source:ident) => {
        (
            simd::Picture::new(
                $source.pixels.as_flattened(),
                $source.width,
                $source.step.1 * C,
            ),
            simd::Located {
                column: &$taps.column,
                row: &$taps.row,
                fx: &$taps.fx,
                fy: &$taps.fy,
            },
        )
    };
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
    /// The two rows of neighbours of each pixel as the AVX2 kernel collects them.
    #[cfg(target_arch = "x86_64")]
    near: simd::Near,
}

impl<const C: usize> Taps<C> {
    pub(crate) const fn new() -> Self {
        Self {
            column: [0; CHUNK],
            row: [0; CHUNK],
            fx: [0; CHUNK],
            fy: [0; CHUNK],
            corners: [[[0; C]; CHUNK]; 4],
            #[cfg(target_arch = "x86_64")]
            near: [[0; CHUNK]; 2],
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
        #[cfg(target_arch = "x86_64")]
        if source.near {
            return self.locate_by::<INSIDE>(source, n, position, fixed_near);
        }
        self.locate_by::<INSIDE>(source, n, position, fixed);
    }

    /// [`Taps::locate`] with the conversion to fixed point that suits the picture.
    #[inline(always)]
    fn locate_by<const INSIDE: bool>(
        &mut self,
        source: &Source<C>,
        n: usize,
        position: impl Fn(usize, f32) -> (f32, f32),
        fixed: impl Fn(f32) -> u32,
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
            let (xi, yi) = (fixed(u * sx), fixed(v * sy));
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

    /// Fills the first `n` pixels of `out`, those of a destination row from column `start` on, from the positions
    /// of `line`, all of them inside the picture, if the AVX2 kernel takes the picture, and says whether it did.
    /// The bytes are those of [`Taps::locate`] and [`Taps::blend`] for the same positions. Where `out` is longer,
    /// up to seven pixels after them are written too, with any value: a whole register is one write.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    pub(crate) fn along(
        &mut self,
        source: &Source<C>,
        line: (simd::Line, usize, usize),
        out: &mut [Dest],
    ) -> bool {
        (C == 3 || C == 4) && source.wide && {
            let (picture, _) = vector_inputs!(self, source);
            let scratch = simd::Scratch {
                offsets: &mut self.column,
                fx: &mut self.fx,
                fy: &mut self.fy,
                near: &mut self.near,
                registers: source.small,
            };
            // SAFETY: `wide` says that the processor has the kernel and that it takes the picture.
            unsafe { simd::along::<C>(picture, source.last, line, scratch, out) };
            true
        }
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
    pub(crate) fn blend(&mut self, source: &Source<C>, out: &mut [Dest]) {
        self.blend_ahead(source, out, 0);
    }

    /// [`Taps::blend`] that also asks the processor for the neighbours `step` pixels further on in the source,
    /// unless `step` is 0, see [`Source::step_to`]. Only the AVX2 kernel does.
    #[inline(always)]
    pub(crate) fn blend_ahead(&mut self, source: &Source<C>, out: &mut [Dest], step: isize) {
        // One line each: coverage counts a generic function by its best instantiation, not by their union.
        (!self.blend_vector(source, out, step)).then(|| self.blend_portable(source, out));
    }

    /// Blends with the vector kernel if there is one for `C` channels, and says whether there was.
    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn blend_vector(&mut self, source: &Source<C>, out: &mut [Dest], step: isize) -> bool {
        (C == 3 || C == 4) && source.wide && {
            let (picture, located) = vector_inputs!(self, source);
            // SAFETY: `wide` says that the processor has the kernel and that it takes the picture.
            unsafe { simd::blend::<C>(picture, located, (&mut self.near, step), out) };
            true
        }
    }

    /// Blends with the vector kernel if there is one for `C` channels, and says whether there was.
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    #[inline(always)]
    fn blend_vector(&self, source: &Source<C>, out: &mut [Dest], _: isize) -> bool {
        let colour = C == 3 || C == 4;
        // A closure, as before there was an AVX2 kernel: the compiler builds the kernel into it.
        colour.then(|| {
            let (picture, located) = vector_inputs!(self, source);
            simd::blend::<C>(picture, located, out);
        });
        colour
    }

    /// There is no vector kernel for this target.
    #[cfg(not(any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_feature = "neon")
    )))]
    #[inline(always)]
    fn blend_vector(&mut self, _: &Source<C>, _: &mut [Dest], _: isize) -> bool {
        false
    }

    /// [`Taps::blend`] in plain Rust.
    #[inline(always)]
    fn blend_portable(&mut self, source: &Source<C>, out: &mut [Dest]) {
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
                pixel[c] = dest(((value as u16 + 8) >> 4) as u8);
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

    /// Rows that enter, leave, cross, miss and graze a picture, of lengths around the eight columns asked at a
    /// time and with coordinates that are not numbers: the ends found on vectors are those of the search.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn the_ends_of_a_row_found_on_vectors_are_those_of_the_search() {
        // The second picture has more columns than the vector kernels take: the search itself answers.
        let pixels = vec![0u8; ((1 << 22) + 1) * 2];
        let sources = [
            Source::<1>::new(&pixels[..40 * 30], (40, 30)),
            Source::<1>::new(&pixels, ((1 << 22) + 1, 2)),
        ];
        let odd = [f32::NAN, f32::INFINITY, -1e30, 0.0];
        let mut lines = Vec::new();
        for k in 0..400u32 {
            let (s, c) = (k as f32 * 0.37).sin_cos();
            let scale = 0.05 + (k % 13) as f32 * 0.21;
            let (u, v) = ((k % 50) as f32 - 5.0, (k % 37) as f32 - 4.0);
            let inverse = [1.0, 0.5, -2.0][(k % 3) as usize];
            lines.push((u, v, c * scale, s * scale, inverse));
        }
        for (i, value) in odd.into_iter().enumerate() {
            lines.push((value, 3.0, 1.0, 0.5, 1.0));
            lines.push((3.0, 2.0, value, odd[(i + 1) % 4], 1.0));
            lines.push((1.0, 1.0, 0.5, 0.25, value));
        }
        for source in &sources {
            for &(u, v, du, dv, inverse) in &lines {
                for n in [0, 1, 7, 8, 9, 16, 33, 200] {
                    let line = simd::Line {
                        u,
                        v,
                        du,
                        dv,
                        inverse,
                    };
                    let position = |x: f32| ((u + du * x) * inverse, (v + dv * x) * inverse);
                    let (got, want) = (
                        source.span_along(n, line, position),
                        source.inside_span(n, position),
                    );
                    assert_eq!(got.len(), want.len(), "{u} {v} {du} {dv} {inverse}, {n}");
                    assert!(want.is_empty() || got == want);
                }
            }
        }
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
                // SAFETY: the kernels write values only.
                unsafe {
                    taps.blend(&source, as_dest(&mut got));
                    taps.blend_portable(&source, as_dest(&mut want));
                }
                assert_eq!(got, want, "{width}x{height}, chunk {k}, {n} pixels");
            }
        }
    }

    #[rstest]
    #[case::not_a_number(f32::NAN)]
    #[case::minus_infinity(f32::NEG_INFINITY)]
    #[case::negative(-3.0)]
    #[case::zero(0.0)]
    #[case::below_a_tie(0.499_999_97)]
    #[case::tie(0.5)]
    #[case::odd_tie(1.5)]
    #[case::even_tie(2.5)]
    #[case::just_below_zero(-0.25)]
    #[case::last_tie(8_388_607.5)]
    #[case::small(4097.0)]
    #[case::below_half(2_147_483_520.0)]
    #[case::half(2_147_483_648.0)]
    #[case::above_half(3_000_000_000.0)]
    #[case::most(4_294_967_040.0)]
    fn a_fixed_position_is_the_rounded_saturating_cast(#[case] x: f32) {
        assert_eq!(fixed(x), x.round() as u32);
    }

    #[cfg(target_arch = "x86_64")]
    #[rstest]
    #[case::nan(f32::NAN)]
    #[case::negative(-70_000.0)]
    #[case::just_below_zero(-0.25)]
    #[case::tie(0.5)]
    #[case::odd_tie(1.5)]
    #[case::small(4097.0)]
    #[case::last_tie(8_388_607.5)]
    #[case::most(2_147_483_520.0)]
    fn the_short_conversion_gives_the_same_steps_below_half_the_range(#[case] x: f32) {
        assert_eq!(fixed_near(x), fixed(x));
        // Beyond it, the largest step below the half.
        assert_eq!(fixed_near(3_000_000_000.0), 2_147_483_520);
        assert_eq!(fixed_near(f32::INFINITY), 2_147_483_520);
    }

    #[test]
    fn a_picture_of_any_size_locates_the_same_pixels() {
        // More columns than the short conversion to fixed point is for, and a picture it is for.
        let wide = vec![0u8; ((1 << 22) + 1) * 2];
        let sources = [
            Source::<1>::new(&wide, ((1 << 22) + 1, 2)),
            Source::<1>::new(&wide[..64], (32, 2)),
        ];
        let positions = [(3.25, 0.5), (-1.0, 0.0), (30.5, 1.0), (40.0, 9.0)];
        let located = sources.each_ref().map(|source| {
            let mut taps = Taps::<1>::new();
            taps.locate::<false>(source, positions.len(), |i, _| positions[i]);
            (taps.column, taps.row, taps.fx, taps.fy)
        });
        // The first three are inside both pictures or outside both, and read the same pixels of each.
        for k in 0..3 {
            assert_eq!(located[0].0[k], located[1].0[k]);
            assert_eq!(located[0].1[k], located[1].1[k]);
            assert_eq!(located[0].2[k], located[1].2[k]);
            assert_eq!(located[0].3[k], located[1].3[k]);
        }
        assert_eq!((located[0].1[1], located[1].1[3]), (OUTSIDE, OUTSIDE));
        assert_eq!(
            (located[0].0[0], located[0].2[0], located[0].3[0]),
            (3, 64, 2048)
        );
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
        assert_eq!(taps.blend_vector(&source, &mut [dest(0); 16], 0), wanted);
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
