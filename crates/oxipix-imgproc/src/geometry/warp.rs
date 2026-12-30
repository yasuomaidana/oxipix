//! Affine and perspective warps with bilinear sampling (`warpAffine`, `warpPerspective`).
//!
//! The transform maps each destination pixel to a source position; positions outside the picture give black
//! (OpenCV's constant border). Matrices are the inverse (destination to source) maps, as `cv::warp*` takes
//! them with `WARP_INVERSE_MAP`.

use super::bilinear::{CHUNK, Dest, GROUP, Source, Taps, as_dest, dest};
#[cfg(target_arch = "x86_64")]
use super::simd::Line;
use crate::bands::{filled, fine_bands};
use image::{ImageBuffer, Pixel};

/// Source position of destination pixel `(x, y)` is `(u + du * x, v + dv * x)` divided by `w + dw * x` when
/// the map is projective: the row-constant part and the per-column step, so no pixel recomputes the whole map.
struct RowMap {
    u: f32,
    v: f32,
    w: f32,
    du: f32,
    dv: f32,
    dw: f32,
}

/// Whether every position of a projective row of `n` pixels is certain to be inside the source. Without a sign change
/// of `w` each coordinate only rises or only falls along the row, so it stays between its values at the two ends;
/// both ends are asked to be a whole pixel inside, far more than rounding can move a position when the terms are no
/// larger than these bounds.
fn row_is_inside<const C: usize>(
    source: &Source<C>,
    n: usize,
    map: &RowMap,
    position: impl Fn(f32) -> (f32, f32),
) -> bool {
    let last = n.saturating_sub(1) as f32;
    let (first_w, last_w) = (map.w, map.w + map.dw * last);
    let smallest = first_w.abs().min(last_w.abs());
    let bounded =
        |start: f32, step: f32, most: f32| start.abs() + step.abs() * last <= most * smallest;
    first_w * last_w > 0.0
        && bounded(map.w, map.dw, 16.0)
        && bounded(map.u, map.du, 1e5)
        && bounded(map.v, map.dv, 1e5)
        && source.well_inside([position(0.0), position(last)])
}

/// Fills one destination row of `C`-channel pixels from its map. When `w` is constant along the row (affine maps
/// have `w = 1`), the row takes one reciprocal rather than one per pixel; `w + 0 * x` is exactly `w`, so the
/// positions are bit for bit those of the general case. Such a row also reads the source in one run of columns:
/// the pixels before and after it are never located or blended, and are cleared unless `row` is `black`
/// already.
// Inlined into the AVX2 build of `fill_band`; elsewhere the compiler decides, as it did before there was one.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn fill_row<const C: usize>(
    (source, taps): (&Source<C>, &mut Taps<C>),
    row: &mut [Dest],
    map: &RowMap,
    black: bool,
) {
    let (u, v, du, dv) = (map.u, map.v, map.du, map.dv);
    if map.dw == 0.0 {
        let inverse = map.w.recip();
        let position = |x: f32| ((u + du * x) * inverse, (v + dv * x) * inverse);
        #[cfg(target_arch = "x86_64")]
        let line = Line {
            u,
            v,
            du,
            dv,
            inverse,
        };
        #[cfg(target_arch = "x86_64")]
        let span = source.span_along(row.len() / C, line, position);
        #[cfg(not(target_arch = "x86_64"))]
        let span = source.inside_span(row.len() / C, position);
        // The AVX2 kernel has a build for such a row, which locates offsets and weights only; elsewhere, and
        // for one or two channels, the chunks. It runs before the pixels after the row are cleared, and may
        // write on them: the last pixels of the row are then one write of a whole register. One line for each
        // path: coverage counts a generic function by its best instantiation, not by their union.
        #[cfg(target_arch = "x86_64")]
        let room = if black { span.end } else { row.len() / C };
        #[cfg(target_arch = "x86_64")]
        let reach = &mut row[span.start * C..room * C];
        #[cfg(target_arch = "x86_64")]
        let done = source.along((line, span.start, span.len()), taps, reach);
        let (before, rest) = row.split_at_mut(span.start * C);
        let (inside, after) = rest.split_at_mut(span.len() * C);
        if !black {
            before.fill(dest(0));
            after.fill(dest(0));
        }
        #[cfg(target_arch = "x86_64")]
        (!done).then(|| fill::<C, true>((source, taps), inside, span.start, position));
        #[cfg(not(target_arch = "x86_64"))]
        fill::<C, true>((source, taps), inside, span.start, position);
    } else {
        let (w, dw) = (map.w, map.dw);
        let position = |x: f32| {
            let inverse = (w + dw * x).recip();
            ((u + du * x) * inverse, (v + dv * x) * inverse)
        };
        if row_is_inside(source, row.len() / C, map, position) {
            fill::<C, true>((source, taps), row, 0, position);
        } else {
            fill::<C, false>((source, taps), row, 0, position);
        }
    }
}

/// Fills `pixels`, the destination columns from `start` on, `CHUNK` at a time, column `x` sampled at
/// `position(x)`.
#[inline(always)]
fn fill<const C: usize, const INSIDE: bool>(
    (source, taps): (&Source<C>, &mut Taps<C>),
    pixels: &mut [Dest],
    start: usize,
    position: impl Fn(f32) -> (f32, f32),
) {
    for (k, chunk) in pixels.chunks_mut(CHUNK * C).enumerate() {
        let first = (start + k * CHUNK) as f32;
        let n = chunk.len() / C;
        // Whole groups, as the vector kernels blend them: the pixels of a group that is not full cost less on
        // vectors with the rest of it than one by one.
        let whole = n.next_multiple_of(GROUP);
        taps.locate::<INSIDE>(source, whole, |_, lane| position(first + lane));
        if INSIDE || taps.any_inside(n) {
            taps.blend(source, chunk);
        } else {
            chunk.fill(dest(0));
        }
    }
}

/// Where the pixels of each destination row read.
enum Positions<'a> {
    /// `RowMap` of each row, and whether the destination is black before the call.
    Rows(&'a (dyn Fn(f32) -> RowMap + Sync), bool),
    /// One source position per destination pixel, row by row, and whether the destination is black before the
    /// call.
    Map(&'a [(f32, f32)], bool),
}

/// Fills the rows of `band`, the first of which is destination row `first`, `width` pixels each. Every byte of a
/// band that `positions` does not call black is written.
// Inlined into the AVX2 build of `fill_band`; elsewhere the compiler decides, as it did before there was one.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn fill_band<const C: usize>(
    source: &Source<C>,
    positions: &Positions,
    width: usize,
    (first, band): (usize, &mut [Dest]),
) {
    // One scratch space for the band: clearing one for every row (3 KB) cost 7 to 16 percent of a 451x300 warp on
    // one thread of the hosted x86_64 runners.
    let mut taps = Taps::<C>::new();
    for (k, row) in band.chunks_exact_mut((width * C).max(1)).enumerate() {
        let y = first + k;
        match positions {
            Positions::Rows(row_map, black) => {
                fill_row::<C>((source, &mut taps), row, &row_map(y as f32), *black);
            }
            Positions::Map(map, black) => {
                let places = (
                    &map[y * width..][..width],
                    rows_ahead(map, y * width, width),
                );
                remap_row::<C>((source, &mut taps), row, places, *black);
            }
        }
    }
}

/// [`fill_band`] and its AVX2 build.
#[cfg(target_arch = "x86_64")]
type Fill<const C: usize> = unsafe fn(&Source<C>, &Positions, usize, (usize, &mut [Dest]));

/// [`fill_band`] compiled with AVX2 where the processor has it, so that the positions are located eight at a time.
#[cfg(target_arch = "x86_64")]
fn fill_band_here<const C: usize>(
    source: &Source<C>,
    positions: &Positions,
    width: usize,
    band: (usize, &mut [Dest]),
) {
    #[target_feature(enable = "avx2")]
    fn wide<const C: usize>(
        source: &Source<C>,
        positions: &Positions,
        width: usize,
        band: (usize, &mut [Dest]),
    ) {
        fill_band(source, positions, width, band);
    }
    // A table rather than an `if`, so that no line is left to processors without AVX2.
    let both: [Fill<C>; 2] = [fill_band::<C>, wide::<C>];
    let found = std::arch::is_x86_feature_detected!("avx2");
    // SAFETY: `wide`, the second entry, is taken only where AVX2 was detected.
    unsafe { both[usize::from(found)](source, positions, width, band) }
}

#[cfg(not(target_arch = "x86_64"))]
use fill_band as fill_band_here;

/// What fills a band of whole destination rows: the number of its first row, and its bytes.
type BandWork<'a> = dyn Fn(usize, &mut [Dest]) + Sync + 'a;

/// Hands `run` the work that samples `C`-channel `raw` (of `size`) into a band of rows `width` pixels wide. The
/// work writes every byte of its band, unless `positions` says that the band is black already: then it leaves
/// the bytes that stay black alone.
fn sample<const C: usize>(
    raw: &[u8],
    size: (usize, usize),
    width: usize,
    positions: &Positions,
    run: &mut dyn FnMut(&BandWork),
) {
    if size.0 == 0 || size.1 == 0 {
        return run(&|_, band: &mut [Dest]| band.fill(dest(0)));
    }
    let source = Source::<C>::new(raw, size);
    run(&|first, band: &mut [Dest]| fill_band_here(&source, positions, width, (first, band)))
}

/// [`sample`] for `channels`-channel pixels. Not generic over the pixel type, so the channel dispatch is
/// compiled once per `run`.
///
/// # Panics
///
/// If `channels` is more than 4.
fn sample_raw(
    (raw, size, channels): (&[u8], (usize, usize), usize),
    width: usize,
    positions: &Positions,
    run: &mut dyn FnMut(&BandWork),
) {
    assert!(channels <= 4, "the warps take pixels of 1 to 4 channels");
    match channels {
        1 => sample::<1>(raw, size, width, positions, run),
        2 => sample::<2>(raw, size, width, positions, run),
        3 => sample::<3>(raw, size, width, positions, run),
        _ => sample::<4>(raw, size, width, positions, run),
    }
}

/// The raw pixels, size and channel count of `image`.
fn raw_source<P: Pixel<Subpixel = u8>>(
    image: &ImageBuffer<P, Vec<u8>>,
) -> (&[u8], (usize, usize), usize) {
    (
        image.as_raw().as_slice(),
        (image.width() as usize, image.height() as usize),
        usize::from(P::CHANNEL_COUNT),
    )
}

/// Samples `image` into every pixel of `out` with `positions`.
fn sample_into<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    out: &mut ImageBuffer<P, Vec<u8>>,
    positions: &Positions,
) where
    P: Pixel<Subpixel = u8>,
{
    let source = raw_source(image);
    let width = out.width() as usize;
    let row = (width * usize::from(P::CHANNEL_COUNT)).max(1);
    sample_raw(source, width, positions, &mut |work| {
        // SAFETY: the work writes values only.
        bands(unsafe { as_dest(out) }, row, work);
    });
}

/// Bytes of a destination from which, on x86_64, a warp called from outside a rayon pool runs inside it.
#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
const POOLED: usize = 1 << 24;

/// [`fine_bands`], from inside the rayon pool when the destination is a large one.
///
/// A thread outside the pool shares bands of eight rows with the threads of the pool, each taking the next one
/// that is free, so a band rarely follows the one its thread filled before: the source lines the last rows left
/// in the caches of the core, and those `remap` asked for ahead of time, serve another thread's band or none.
/// Inside the pool rayon gives a thread long runs of rows. On the hosted x86_64 runners (five processor types,
/// each timing both ways in one job) `remap` of 3840x2160 took 9 to 12 percent more time from outside the pool
/// than from inside it and that of 1920x1080 1 to 3 percent more, but that of 640x480 2 to 8 percent less: there
/// the wait for the pool to wake the caller is too large a share, so smaller destinations stay as they were.
#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
fn bands(out: &mut [Dest], row_len: usize, work: &BandWork) {
    let stays = out.len() < POOLED || crate::rows::on_pool_thread();
    if stays {
        fine_bands(out, row_len, work);
    } else {
        rayon::scope(|_| fine_bands(out, row_len, work));
    }
    #[cfg(any(test, not(target_vendor = "apple")))]
    if (crate::rows::PARALLEL_MIN_ELEMENTS..BRIEF).contains(&out.len()) {
        super::linger::keep_awake(KEPT);
    }
}

/// Bytes of a destination below which a warp on several threads is over in a fraction of a millisecond, so that
/// the time to wake the threads for the next one counts: see [`super::linger::keep_awake`]. Measured up to 640x480
/// in three channels.
#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
#[cfg_attr(all(target_vendor = "apple", not(test)), allow(dead_code))]
const BRIEF: usize = 1 << 22;

/// Threads kept awake after a brief warp: those of the hosted runners it was measured on, less the caller.
#[cfg(all(target_arch = "x86_64", feature = "parallel"))]
#[cfg_attr(all(target_vendor = "apple", not(test)), allow(dead_code))]
const KEPT: usize = 3;

#[cfg(not(all(target_arch = "x86_64", feature = "parallel")))]
use fine_bands as bands;

/// Whether the bands of a new picture are black when the work gets them. On x86_64 they are not: the work
/// writes every byte once, into memory that nothing cleared (clearing first cost up to 13 percent of a 3840x2160
/// `remap` on the hosted x86_64 runners). Elsewhere each band is cleared by the thread that takes it.
const NEW_IS_BLACK: bool = cfg!(not(target_arch = "x86_64"));

/// `len` new bytes filled by `work` on bands of rows of `row_len` bytes.
///
/// # Safety
///
/// `work` must write every byte of each band it is given.
#[cfg(target_arch = "x86_64")]
unsafe fn new_bytes(len: usize, row_len: usize, work: &BandWork) -> Vec<u8> {
    let mut data = Vec::new();
    data.reserve_exact(len);
    bands(&mut data.spare_capacity_mut()[..len], row_len, work);
    // SAFETY: `fine_bands` hands every one of the `len` bytes to one band, and the caller's `work` writes
    // every byte of a band.
    unsafe { data.set_len(len) };
    data
}

/// `len` new bytes filled by `work` on bands of rows of `row_len` bytes, which arrive black.
///
/// # Safety
///
/// None here: the signature is that of the x86_64 build.
#[cfg(not(target_arch = "x86_64"))]
unsafe fn new_bytes(len: usize, row_len: usize, work: &BandWork) -> Vec<u8> {
    filled(len, |out| out.zeroed_fine_bands(row_len, work))
}

/// [`sample_into`] a new `width` x `height` picture, whose memory is not cleared up front as that of a new
/// [`ImageBuffer`] would be.
fn sample_new<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    (width, height): (u32, u32),
    positions: &Positions,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let row = width as usize * usize::from(P::CHANNEL_COUNT);
    let len = row
        .checked_mul(height as usize)
        .expect("the size of the picture overflows usize");
    if image.is_empty() {
        // Nothing to read: black, cleared band by band on the threads of the warps.
        let data = filled(len, |out| out.zeroed_fine_bands(row.max(1), &|_, _| {}));
        return ImageBuffer::from_raw(width, height, data)
            .expect("the buffer has the size of the picture");
    }
    let mut data = Vec::new();
    sample_raw(raw_source(image), width as usize, positions, &mut |work| {
        // SAFETY: the work of `sample` writes every byte of a band that is not black, see `NEW_IS_BLACK`.
        data = unsafe { new_bytes(len, row.max(1), work) };
    });
    ImageBuffer::from_raw(width, height, data).expect("the buffer has the size of the picture")
}

/// The row map of the projective matrix `m`.
fn projective_rows(m: &[f32; 9]) -> impl Fn(f32) -> RowMap + Sync + '_ {
    |y| RowMap {
        u: m[1] * y + m[2],
        v: m[4] * y + m[5],
        w: m[7] * y + m[8],
        du: m[0],
        dv: m[3],
        dw: m[6],
    }
}

/// Affine warp; `m = [a, b, c, d, e, f]` maps destination `(x, y)` to source `(a x + b y + c, d x + e y + f)`.
///
/// # Panics
///
/// If the pixel type has more than 4 channels (every pixel type of the `image` crate has 1 to 4).
#[must_use]
pub fn warp_affine<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    m: &[f32; 6],
    (ow, oh): (u32, u32),
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    // The affine map is the perspective one with a constant `w = 1`.
    warp_perspective(image, &projective(m), (ow, oh))
}

/// The affine map `m` as a 3x3 matrix with a constant `w = 1`, whose division leaves positions unchanged.
fn projective(m: &[f32; 6]) -> [f32; 9] {
    [m[0], m[1], m[2], m[3], m[4], m[5], 0.0, 0.0, 1.0]
}

/// [`warp_affine`] into every pixel of an existing picture, whose size is the destination size; reusing `out`
/// saves the allocation and the zeroing of a new picture.
///
/// # Panics
///
/// If the pixel type has more than 4 channels.
pub fn warp_affine_into<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    m: &[f32; 6],
    out: &mut ImageBuffer<P, Vec<u8>>,
) where
    P: Pixel<Subpixel = u8>,
{
    warp_perspective_into(image, &projective(m), out);
}

/// Perspective warp; `m` is the row-major 3x3 matrix taking destination `(x, y)` to the source position
/// `((m0 x + m1 y + m2) / w, (m3 x + m4 y + m5) / w)` with `w = m6 x + m7 y + m8`.
///
/// # Panics
///
/// If the pixel type has more than 4 channels (every pixel type of the `image` crate has 1 to 4).
#[must_use]
pub fn warp_perspective<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    m: &[f32; 9],
    (ow, oh): (u32, u32),
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    sample_new(
        image,
        (ow, oh),
        &Positions::Rows(&projective_rows(m), NEW_IS_BLACK),
    )
}

/// [`warp_perspective`] into every pixel of an existing picture, whose size is the destination size.
///
/// # Panics
///
/// If the pixel type has more than 4 channels.
pub fn warp_perspective_into<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    m: &[f32; 9],
    out: &mut ImageBuffer<P, Vec<u8>>,
) where
    P: Pixel<Subpixel = u8>,
{
    sample_into(image, out, &Positions::Rows(&projective_rows(m), false));
}

/// Source positions of destination pixels, in row order.
type Places<'a> = &'a [(f32, f32)];

/// The positions of the row two rows after the one that starts at `start` in `map`, and of those after it:
/// the row whose source lines `remap` asks the processor for, see [`Source::step_to`].
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn rows_ahead(map: Places, start: usize, width: usize) -> Places {
    map.get(start + 2 * width..).unwrap_or(&[])
}

/// No positions: only x86_64 asks for source lines ahead of time, see [`Source::step_to`].
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn rows_ahead<'a>(_: Places<'a>, _: usize, _: usize) -> Places<'a> {
    &[]
}

/// Fills one destination row of `C`-channel pixels from `positions`, the source position of each of its pixels;
/// `ahead` is what [`rows_ahead`] gives for this row.
// Inlined into the AVX2 build of `fill_band`; elsewhere the compiler decides, as it did before there was one.
#[cfg_attr(target_arch = "x86_64", inline(always))]
fn remap_row<const C: usize>(
    (source, taps): (&Source<C>, &mut Taps<C>),
    row: &mut [Dest],
    (positions, ahead): (Places, Places),
    black: bool,
) {
    let chunks = row.chunks_mut(CHUNK * C).zip(positions.chunks(CHUNK));
    for (k, (chunk, positions)) in chunks.enumerate() {
        // Telling that a chunk reads nothing takes four comparisons a pixel, locating it several times that.
        if source.reads_any(positions) {
            let middle = positions.len() / 2;
            let step = source.step_to(positions[middle], ahead.get(k * CHUNK + middle));
            taps.locate::<false>(source, positions.len(), |i, _| positions[i]);
            taps.blend_ahead(source, chunk, step);
        } else if !black {
            chunk.fill(dest(0));
        }
    }
}

/// Bilinear remap (`cv::remap` with `INTER_LINEAR` and a constant black border): destination pixel `(x, y)` of
/// the `size` result takes the source picture at `map[y * size.0 + x]`, a `(column, row)` position in pixels.
///
/// Positions outside `0..=width - 1` by `0..=height - 1` give black. Positions are rounded to 1/256 pixel across
/// and 1/4096 down and blended with integer weights, so each channel is within one level of a bilinear blend
/// done in `f32`.
///
/// # Panics
///
/// If `map` does not hold one position per destination pixel, or if the pixel type has more than 4 channels.
#[must_use]
pub fn remap<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    map: &[(f32, f32)],
    (ow, oh): (u32, u32),
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    assert_one_position_per_pixel(map, (ow, oh));
    sample_new(image, (ow, oh), &Positions::Map(map, NEW_IS_BLACK))
}

/// Panics unless `map` holds one source position for every pixel of a `width` x `height` picture.
fn assert_one_position_per_pixel(map: &[(f32, f32)], (width, height): (u32, u32)) {
    assert_eq!(
        map.len(),
        width as usize * height as usize,
        "remap takes one source position per destination pixel"
    );
}

/// [`remap`] into every pixel of an existing picture, whose size is the destination size.
///
/// # Panics
///
/// As [`remap`].
pub fn remap_into<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    map: &[(f32, f32)],
    out: &mut ImageBuffer<P, Vec<u8>>,
) where
    P: Pixel<Subpixel = u8>,
{
    assert_one_position_per_pixel(map, out.dimensions());
    sample_into(image, out, &Positions::Map(map, false));
}

/// Inverse of an affine map `[a, b, c, d, e, f]`, or `None` when it is singular.
#[must_use]
pub fn invert_affine(m: &[f32; 6]) -> Option<[f32; 6]> {
    let det = m[0] * m[4] - m[1] * m[3];
    if det.abs() < 1e-12 {
        return None;
    }
    let (a, b, d, e) = (m[4] / det, -m[1] / det, -m[3] / det, m[0] / det);
    Some([a, b, -(a * m[2] + b * m[5]), d, e, -(d * m[2] + e * m[5])])
}

/// Solves the 8x8 linear system whose augmented rows are `a` (eight coefficients, then the right-hand side) by
/// Gauss-Jordan elimination with partial pivoting, or `None` when it is singular.
#[doc(hidden)] // shared with oxipix-mosaic; not part of the public API
pub fn solve8(mut a: [[f64; 9]; 8]) -> Option<[f64; 8]> {
    for col in 0..8 {
        let pivot = (col..8).max_by(|i, j| a[*i][col].abs().total_cmp(&a[*j][col].abs()))?;
        if a[pivot][col].abs() < 1e-9 {
            return None;
        }
        a.swap(col, pivot);
        for row in (0..8).filter(|r| *r != col) {
            let factor = a[row][col] / a[col][col];
            let source = a[col];
            a[row]
                .iter_mut()
                .zip(source)
                .for_each(|(r, s)| *r -= factor * s);
        }
    }
    Some(std::array::from_fn(|i| a[i][8] / a[i][i]))
}

/// The 3x3 homography taking each `from` point to the matching `to` point, or `None` for degenerate points.
/// Use it with the points swapped to get the destination-to-source map `warp_perspective` takes.
#[must_use]
pub fn homography(from: &[(f32, f32); 4], to: &[(f32, f32); 4]) -> Option<[f32; 9]> {
    let mut a = [[0.0f64; 9]; 8];
    for (i, ((x, y), (u, v))) in from.iter().zip(to).enumerate() {
        let (x, y, u, v) = (f64::from(*x), f64::from(*y), f64::from(*u), f64::from(*v));
        a[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, u];
        a[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y, v];
    }
    let solved = solve8(a)?;
    let mut h = [1.0f32; 9];
    for (slot, value) in h.iter_mut().zip(solved) {
        *slot = value as f32;
    }
    Some(h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;
    use image::{GrayImage, Luma, Rgb, RgbImage};

    #[test]
    fn the_identity_keeps_the_picture() {
        let image = noise(21, 13, 5);
        assert_eq!(
            warp_affine(&image, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (21, 13)),
            image
        );
        assert_eq!(
            warp_perspective(
                &image,
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                (21, 13)
            ),
            image
        );
    }

    #[test]
    fn a_shift_moves_pixels_and_fills_the_rest_with_black() {
        let image = GrayImage::from_fn(10, 4, |x, _| Luma([(x * 20 + 10) as u8]));
        let moved = warp_affine(&image, &[1.0, 0.0, -3.0, 0.0, 1.0, 0.0], (10, 4));
        assert_eq!(moved.get_pixel(5, 1).0[0], image.get_pixel(2, 1).0[0]);
        assert_eq!(moved.get_pixel(1, 1).0[0], 0);
        let half = warp_affine(&image, &[1.0, 0.0, 0.5, 0.0, 1.0, 0.0], (10, 4));
        assert_eq!(half.get_pixel(2, 0).0[0], 60);
    }

    #[test]
    fn the_row_incremental_map_matches_the_per_pixel_division() {
        let image = noise(64, 48, 9);
        let m = [0.9f32, 0.12, 3.0, -0.08, 1.05, 1.5, 0.0004, 0.0002, 1.0];
        let out = warp_perspective(&image, &m, (60, 44));
        for (x, y, pixel) in out.enumerate_pixels() {
            let (fx, fy) = (x as f32, y as f32);
            let w = m[6] * fx + m[7] * fy + m[8];
            let (u, v) = (
                (m[0] * fx + m[1] * fy + m[2]) / w,
                (m[3] * fx + m[4] * fy + m[5]) / w,
            );
            if u < 0.0 || v < 0.0 || u > 63.0 || v > 47.0 {
                continue;
            }
            let (x0, y0) = (u as u32, v as u32);
            let at = |dx: u32, dy: u32| {
                f32::from(image.get_pixel((x0 + dx).min(63), (y0 + dy).min(47)).0[0])
            };
            let (a, b) = (u - x0 as f32, v - y0 as f32);
            let top = at(0, 0) + (at(1, 0) - at(0, 0)) * a;
            let bottom = at(0, 1) + (at(1, 1) - at(0, 1)) * a;
            let want = (top + (bottom - top) * b + 0.5) as u8;
            assert!(
                pixel.0[0].abs_diff(want) <= 1,
                "({x}, {y}): {} against {want}",
                pixel.0[0]
            );
        }
    }

    /// The warp of `image` by `m` computed with no knowledge of where the source lies: every destination pixel
    /// gets its position and goes through the sampler.
    fn warp_by_map<P>(
        image: &ImageBuffer<P, Vec<u8>>,
        m: &[f32; 6],
        (ow, oh): (u32, u32),
    ) -> ImageBuffer<P, Vec<u8>>
    where
        P: Pixel<Subpixel = u8>,
    {
        let map: Vec<(f32, f32)> = (0..oh)
            .flat_map(|y| (0..ow).map(move |x| (x as f32, y as f32)))
            .map(|(x, y)| (m[1] * y + m[2] + m[0] * x, m[4] * y + m[5] + m[3] * x))
            .collect();
        remap(image, &map, (ow, oh))
    }

    #[test]
    fn affine_warps_equal_the_per_pixel_map_wherever_the_source_lies() {
        let image = image::RgbImage::from_fn(97, 61, |x, y| {
            Rgb([(x * 7 + y * 3) as u8, (x * y) as u8, (x ^ y) as u8])
        });
        let turn = |degrees: f32, scale: f32, dx: f32, dy: f32| {
            let (s, c) = degrees.to_radians().sin_cos();
            [c * scale, -s * scale, dx, s * scale, c * scale, dy]
        };
        let mut maps = vec![
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 96.0, 0.0, -1.0, 60.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 5.5, 0.0, 0.0, 7.25],
            [0.0, 0.0, -1.0, 0.0, 0.0, 7.0],
            [1.0, 0.0, 500.0, 0.0, 1.0, 0.0],
            [1e-9, 0.0, 96.0, 0.0, 1e9, 0.0],
            [f32::INFINITY, 0.0, 0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, f32::NAN, 0.0, 1.0, 0.0],
        ];
        for k in 0..72 {
            let k = k as f32;
            maps.push(turn(5.0 * k, 0.3 + 0.05 * k, 48.0 - k, 30.0 + 0.7 * k));
            maps.push(turn(5.0 * k, 1.0 / 0.6, -20.3, 11.9));
        }
        for m in &maps {
            for size in [(1, 1), (63, 5), (97, 61), (200, 130)] {
                assert!(
                    warp_affine(&image, m, size) == warp_by_map(&image, m, size),
                    "map {m:?}, size {size:?}"
                );
            }
        }
    }

    /// Colour pictures of every shape the kernels treat apart (one pixel, one row, one column, and sides around
    /// the vector widths), turned, scaled and moved so that rows start, end and stay inside the source: the
    /// kernel that follows an affine row must give the bytes of the sampler given every position.
    fn affine_rows_equal_the_map<P>()
    where
        P: Pixel<Subpixel = u8>,
    {
        let channels = u32::from(P::CHANNEL_COUNT);
        for (w, h) in [(1, 1), (1, 9), (9, 1), (2, 2), (3, 2), (8, 8), (37, 23)] {
            let data: Vec<u8> = (0..w * h * channels)
                .map(|i| (i.wrapping_mul(167) >> 2) as u8 ^ (i as u8).wrapping_mul(29))
                .collect();
            let image = ImageBuffer::<P, _>::from_raw(w, h, data).expect("size");
            let (cx, cy) = ((w - 1) as f32 / 2.0, (h - 1) as f32 / 2.0);
            let mut maps = vec![
                [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.5, 0.0, 0.0, 0.0, 0.5, 0.0],
                [-1.0, 0.0, (w - 1) as f32, 0.0, -1.0, (h - 1) as f32],
                [0.0, 0.0, cx, 0.0, 0.0, cy],
                [0.25, 0.0, -3.0, 0.0, 0.25, -2.0],
            ];
            for k in 0..24 {
                let (s, c) = (15.0 * k as f32).to_radians().sin_cos();
                let scale = 0.11 + 0.07 * k as f32;
                maps.push([c * scale, -s * scale, cx, s * scale, c * scale, cy]);
                maps.push([c * scale, -s * scale, -1.5, s * scale, c * scale, 0.25]);
            }
            for m in &maps {
                for size in [(1, 1), (7, 3), (8, 2), (9, 2), (70, 5), (131, 40)] {
                    assert!(
                        warp_affine(&image, m, size).into_raw()
                            == warp_by_map(&image, m, size).into_raw(),
                        "{channels} channels, {w}x{h}, map {m:?}, size {size:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn affine_rows_of_colour_pictures_equal_the_per_pixel_map() {
        affine_rows_equal_the_map::<Rgb<u8>>();
        affine_rows_equal_the_map::<image::Rgba<u8>>();
        affine_rows_equal_the_map::<Luma<u8>>();
    }

    /// A source of more bytes than the kernel of affine rows loads straight into registers: rows that turn, and
    /// rows that end on the last pixels of the picture.
    fn affine_rows_of_a_large_source_equal_the_map<P>(w: u32, h: u32)
    where
        P: Pixel<Subpixel = u8>,
    {
        let channels = u32::from(P::CHANNEL_COUNT);
        let data: Vec<u8> = (0..w * h * channels)
            .map(|i| (i.wrapping_mul(167) >> 3) as u8 ^ i as u8)
            .collect();
        let image = ImageBuffer::<P, _>::from_raw(w, h, data).expect("size");
        let (wf, hf) = (w as f32, h as f32);
        let maps = [
            [6.2, -3.6, 40.0, 3.6, 6.2, -30.5],
            [1.0, 0.0, wf - 140.0, 0.0, 1.0, hf - 7.0],
            [0.5, 0.0, wf - 60.25, 0.0, 0.5, hf - 3.5],
        ];
        for m in &maps {
            for size in [(150, 9), (71, 5)] {
                assert!(
                    warp_affine(&image, m, size).into_raw()
                        == warp_by_map(&image, m, size).into_raw(),
                    "{channels} channels, map {m:?}, size {size:?}"
                );
            }
        }
    }

    #[test]
    fn affine_rows_of_large_colour_pictures_equal_the_per_pixel_map() {
        affine_rows_of_a_large_source_equal_the_map::<Rgb<u8>>(1200, 1180);
        affine_rows_of_a_large_source_equal_the_map::<image::Rgba<u8>>(1100, 960);
    }

    /// Perspective maps whose rows lie well inside the source, cross its border, graze it or cross the horizon,
    /// each against the sampler given every position.
    #[test]
    fn perspective_warps_equal_the_per_pixel_map_wherever_the_source_lies() {
        let image = image::RgbImage::from_fn(97, 61, |x, y| {
            Rgb([(x * 7 + y * 3) as u8, (x * y) as u8, (x ^ y) as u8])
        });
        let mut maps = vec![
            [0.5, 0.01, 10.0, 0.02, 0.5, 8.0, 0.0001, 0.0002, 1.0],
            [
                -0.5, -0.01, -10.0, -0.02, -0.5, -8.0, -0.0001, -0.0002, -1.0,
            ],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1e-7, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1e-7, 0.0, 1.0],
            [1.0, 0.0, 5.0, 0.0, 1.0, 5.0, -0.02, 0.0, 1.0],
            [1e8, 0.0, 3e9, 0.0, 1e8, 2e9, 1e6, 0.0, 1e8],
            [1.0, 0.0, f32::NAN, 0.0, 1.0, 0.0, 0.001, 0.0, 1.0],
        ];
        for k in 0..60 {
            let k = k as f32;
            let tilt = 0.00002 * k;
            maps.push([
                0.4 + 0.02 * k,
                0.003 * k - 0.09,
                30.0 - k,
                0.002 * k,
                0.3 + 0.015 * k,
                20.0 - 0.5 * k,
                tilt,
                -tilt / 2.0,
                1.0,
            ]);
        }
        for m in &maps {
            for (ow, oh) in [(1, 1), (63, 5), (97, 61), (200, 130)] {
                let map: Vec<(f32, f32)> = (0..oh)
                    .flat_map(|y| (0..ow).map(move |x| (x as f32, y as f32)))
                    .map(|(x, y)| {
                        let inverse = (m[7] * y + m[8] + m[6] * x).recip();
                        (
                            (m[1] * y + m[2] + m[0] * x) * inverse,
                            (m[4] * y + m[5] + m[3] * x) * inverse,
                        )
                    })
                    .collect();
                assert!(
                    warp_perspective(&image, m, (ow, oh)) == remap(&image, &map, (ow, oh)),
                    "map {m:?}, size ({ow}, {oh})"
                );
            }
        }
    }

    #[test]
    fn an_affine_warp_into_a_used_picture_clears_the_pixels_outside_the_source() {
        let image = noise(20, 20, 4);
        let m = [1.0, 0.0, -7.0, 0.0, 1.0, -3.0];
        let mut out = GrayImage::from_pixel(40, 30, Luma([255]));
        warp_affine_into(&image, &m, &mut out);
        assert_eq!(out, warp_affine(&image, &m, (40, 30)));
    }

    #[test]
    fn a_new_perspective_warp_equals_one_into_a_used_picture() {
        let image = noise(64, 48, 11);
        let m = [1.1f32, 0.1, -9.0, 0.05, 0.9, -4.0, 0.0007, 0.0003, 1.0];
        for size in [(0, 0), (0, 5), (1, 1), (80, 70), (700, 500)] {
            let mut used = GrayImage::from_pixel(size.0, size.1, Luma([255]));
            warp_perspective_into(&image, &m, &mut used);
            assert_eq!(warp_perspective(&image, &m, size), used, "size {size:?}");
        }
        assert!(
            warp_perspective(&GrayImage::new(0, 0), &m, (3, 3))
                .iter()
                .all(|v| *v == 0)
        );
        let mut used = GrayImage::from_pixel(3, 3, Luma([255]));
        warp_perspective_into(&GrayImage::new(0, 0), &m, &mut used);
        assert!(used.iter().all(|v| *v == 0));
    }

    /// Maps that leave whole chunks, whole groups of four and single pixels outside the source, written into a
    /// used picture: every destination pixel must be what it is when it is remapped on its own.
    #[test]
    fn pixels_outside_the_source_are_black_wherever_they_fall_in_a_chunk() {
        let image = RgbImage::from_fn(9, 7, |x, y| {
            Rgb([(x * 20 + 9) as u8, (y * 30 + 7) as u8, 99])
        });
        let (width, height) = (200u32, 4u32);
        let map: Vec<(f32, f32)> = (0..width * height)
            .map(|i| {
                let (x, y) = (i % width, i / width);
                let outside = match y {
                    0 => true,
                    1 => x < 64 || (x / 4) % 2 == 0,
                    2 => x % 3 != 0,
                    _ => x != 130,
                };
                (if outside { -5.0 } else { (x % 9) as f32 }, (x % 7) as f32)
            })
            .collect();
        let mut used = RgbImage::from_pixel(width, height, Rgb([255, 255, 255]));
        remap_into(&image, &map, &mut used);
        for (pixel, position) in used.pixels().zip(&map) {
            assert_eq!(*pixel, *remap(&image, &[*position], (1, 1)).get_pixel(0, 0));
        }
    }

    /// One channel of the fixed-point bilinear blend, one pixel at a time and with no vectors: the column in
    /// 1/256 and the row in 1/4096 of a pixel, black outside the source.
    fn blended(
        image: &[u8],
        (w, h): (usize, usize),
        (channels, c): (usize, usize),
        at: (f32, f32),
    ) -> u8 {
        let (u, v) = at;
        if !(u >= 0.0 && v >= 0.0 && u <= (w - 1) as f32 && v <= (h - 1) as f32) {
            return 0;
        }
        let (xi, yi) = ((u * 256.0).round() as usize, (v * 4096.0).round() as usize);
        let (x, y) = (
            (xi >> 8).min(w.saturating_sub(2)),
            (yi >> 12).min(h.saturating_sub(2)),
        );
        let (fx, fy) = (xi - (x << 8), yi - (y << 12));
        let p = |dx: usize, dy: usize| {
            usize::from(image[((y + dy).min(h - 1) * w + (x + dx).min(w - 1)) * channels + c])
        };
        let row = |dy| p(0, dy) * (256 - fx) + p(1, dy) * fx;
        let value = (row(0) * (4096 - fy) + row(1) * fy) >> 16;
        ((value + 8) >> 4) as u8
    }

    /// Positions on, next to and far from the borders, exact halves of both fixed-point steps and values that are
    /// not numbers, in rows of every length around the vector widths: every byte is that of [`blended`].
    fn remap_equals_the_scalar_blend<P>()
    where
        P: Pixel<Subpixel = u8>,
    {
        let channels = usize::from(P::CHANNEL_COUNT);
        for (w, h) in [(1, 1), (1, 5), (5, 1), (2, 2), (37, 9)] {
            let data: Vec<u8> = (0..w * h * channels)
                .map(|i| (i.wrapping_mul(167) >> 2) as u8 ^ (i as u8).wrapping_mul(29))
                .collect();
            let image = ImageBuffer::<P, _>::from_raw(w as u32, h as u32, data.clone()).unwrap();
            let odd = [
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                1e30,
                -1e30,
                -0.0,
                -1e-9,
            ];
            let along = |i: usize, side: usize, step: f32| match i % 23 {
                k @ 0..7 => odd[k],
                k @ 7..10 => (side - 1) as f32 + (k as f32 - 8.0) * step,
                k => ((i * 7919 + k) % (side * 4096 + 1)) as f32 * step,
            };
            for width in (1..=20).chain([63, 64, 65, 200]) {
                let map: Vec<(f32, f32)> = (0..width * 3)
                    .map(|i| match i / width {
                        // Wholly inside, so that groups take no pixel from outside.
                        0 => ((i % w) as f32, (i % h) as f32 * 0.5),
                        1 => (along(i, w, 1.0 / 512.0), along(i / 3, h, 1.0 / 8192.0)),
                        _ => (along(i / 2, w, 1.0 / 4096.0), (i % h) as f32),
                    })
                    .collect();
                let got = remap(&image, &map, (width as u32, 3)).into_raw();
                let want: Vec<u8> = map
                    .iter()
                    .flat_map(|&at| (0..channels).map(move |c| (at, c)))
                    .map(|(at, c)| blended(&data, (w, h), (channels, c), at))
                    .collect();
                assert_eq!(got, want, "{channels} channels, {w}x{h}, rows of {width}");
            }
        }
    }

    #[test]
    fn remap_equals_a_pixel_by_pixel_scalar_blend() {
        remap_equals_the_scalar_blend::<Luma<u8>>();
        remap_equals_the_scalar_blend::<image::LumaA<u8>>();
        remap_equals_the_scalar_blend::<Rgb<u8>>();
        remap_equals_the_scalar_blend::<image::Rgba<u8>>();
    }

    #[test]
    fn remap_of_a_large_source_equals_the_scalar_blend() {
        // More bytes than the size from which x86_64 asks for the source lines of the rows ahead.
        let (w, h) = (2100usize, 2000usize);
        let data: Vec<u8> = (0..w * h * 4)
            .map(|i| (i.wrapping_mul(167) >> 3) as u8 ^ i as u8)
            .collect();
        let image = image::RgbaImage::from_raw(w as u32, h as u32, data.clone()).expect("size");
        // A turn that starts left of the picture and reads a new source row at every pixel.
        let (ow, oh) = (150u32, 9u32);
        let map: Vec<(f32, f32)> = (0..oh)
            .flat_map(|y| (0..ow).map(move |x| (x as f32, y as f32)))
            .map(|(x, y)| (13.4 * x - 7.9 * y - 40.0, 7.9 * x + 13.4 * y + 500.5))
            .collect();
        let out = remap(&image, &map, (ow, oh));
        for (pixel, at) in out.pixels().zip(&map) {
            let want: [u8; 4] = std::array::from_fn(|c| blended(&data, (w, h), (4, c), *at));
            assert_eq!(pixel.0, want, "at {at:?}");
        }
    }

    #[test]
    fn a_band_that_is_black_already_gets_the_bytes_of_one_that_is_not() {
        let image = noise(64, 48, 5);
        let source = Source::<1>::new(image.as_raw(), (64, 48));
        let (width, height) = (200usize, 60usize);
        // The source lies in the middle of the rows: whole chunks before and after it read nothing.
        let matrix = projective(&[1.0, 0.0, -70.0, 0.0, 1.0, -5.0]);
        let rows = projective_rows(&matrix);
        let map: Vec<(f32, f32)> = (0..width * height)
            .map(|i| ((i % width) as f32 - 70.0, (i / width) as f32 - 5.0))
            .collect();
        let filled_from = |positions: &Positions, before: u8| {
            let mut band = vec![before; width * height];
            // SAFETY: the kernels write values only.
            fill_band::<1>(
                &source,
                positions,
                width,
                (0, unsafe { as_dest(&mut band) }),
            );
            band
        };
        let by_rows = filled_from(&Positions::Rows(&rows, false), 255);
        assert_eq!(filled_from(&Positions::Rows(&rows, true), 0), by_rows);
        assert_eq!(filled_from(&Positions::Map(&map, true), 0), by_rows);
        assert_eq!(filled_from(&Positions::Map(&map, false), 255), by_rows);
        assert!(by_rows.iter().any(|v| *v != 0));
    }

    #[test]
    fn a_large_destination_gets_the_bytes_of_a_small_one() {
        // More bytes than the size from which x86_64 fills a destination from inside the pool.
        let image = noise(64, 48, 3);
        // Quarters and whole numbers, so that the rows of the small picture below get the same positions.
        let m = [1.0, 0.25, -3000.0, -0.25, 1.0, -40.5];
        let large = warp_affine(&image, &m, (4200, 4000));
        let mut used = GrayImage::from_pixel(4200, 4000, Luma([255]));
        warp_affine_into(&image, &m, &mut used);
        assert!(large == used);
        // The rows that read the source, filled on this thread.
        let rows = 704..840u32;
        let first = rows.start as f32;
        let shifted = [
            m[0],
            m[1],
            m[2] + m[1] * first,
            m[3],
            m[4],
            m[5] + m[4] * first,
        ];
        let small = warp_affine(&image, &shifted, (4200, rows.len() as u32));
        let from = rows.start as usize * 4200;
        assert!(large.as_raw()[from..][..small.len()] == **small.as_raw());
        assert!(small.iter().any(|v| *v != 0));
        assert!(large.as_raw()[..from].iter().all(|v| *v == 0));
    }

    #[test]
    fn every_channel_count_is_warped() {
        use image::{LumaA, Rgba};
        let shift = [1.0, 0.0, -1.0, 0.0, 1.0, 0.0];
        let grey_alpha = image::GrayAlphaImage::from_fn(5, 3, |x, _| LumaA([(x * 10) as u8, 200]));
        let moved = warp_affine(&grey_alpha, &shift, (5, 3));
        assert_eq!(moved.get_pixel(3, 1), &LumaA([20, 200]));
        let rgba = image::RgbaImage::from_fn(5, 3, |x, _| Rgba([(x * 10) as u8, 1, 2, 255]));
        assert_eq!(
            warp_affine(&rgba, &shift, (5, 3)).get_pixel(3, 1),
            &Rgba([20, 1, 2, 255])
        );
    }

    #[test]
    fn colour_pictures_and_empty_sources_are_handled() {
        let rgb = RgbImage::from_pixel(6, 6, Rgb([9, 99, 199]));
        assert_eq!(
            warp_affine(&rgb, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (6, 6)),
            rgb
        );
        let empty = GrayImage::new(0, 0);
        assert!(
            warp_affine(&empty, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (3, 3))
                .iter()
                .all(|v| *v == 0)
        );
    }

    #[test]
    fn affine_inversion_round_trips_and_singular_maps_fail() {
        let m = [0.8, -0.3, 12.0, 0.3, 0.8, -4.0];
        let inv = invert_affine(&m).unwrap();
        let (x, y) = (7.0f32, 11.0f32);
        let (u, v) = (m[0] * x + m[1] * y + m[2], m[3] * x + m[4] * y + m[5]);
        assert!((inv[0] * u + inv[1] * v + inv[2] - x).abs() < 1e-3);
        assert!((inv[3] * u + inv[4] * v + inv[5] - y).abs() < 1e-3);
        assert!(invert_affine(&[1.0, 2.0, 0.0, 2.0, 4.0, 0.0]).is_none());
    }

    #[test]
    fn a_homography_maps_the_corners_and_warps_a_quad_to_a_rectangle() {
        let quad = [(10.0, 5.0), (90.0, 12.0), (85.0, 70.0), (6.0, 60.0)];
        let page = [(0.0, 0.0), (79.0, 0.0), (79.0, 59.0), (0.0, 59.0)];
        let h = homography(&quad, &page).unwrap();
        for (p, q) in quad.iter().zip(&page) {
            let w = h[6] * p.0 + h[7] * p.1 + h[8];
            assert!(((h[0] * p.0 + h[1] * p.1 + h[2]) / w - q.0).abs() < 1e-2);
            assert!(((h[3] * p.0 + h[4] * p.1 + h[5]) / w - q.1).abs() < 1e-2);
        }
        let back = homography(&page, &quad).unwrap();
        let image = noise(100, 80, 3);
        let flat = warp_perspective(&image, &back, (80, 60));
        assert_eq!(flat.dimensions(), (80, 60));
        assert!(
            flat.get_pixel(40, 30).0[0] == image.get_pixel(48, 36).0[0]
                || flat.iter().any(|v| *v > 0)
        );
        assert!(homography(&[(0.0, 0.0); 4], &page).is_none());
    }
}
