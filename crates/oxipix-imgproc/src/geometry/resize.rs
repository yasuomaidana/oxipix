//! `resize` with `INTER_LINEAR` on 8-bit pictures of 1 to 4 channels, bit-exact with OpenCV 5.1, and
//! [`resize_area`] with `INTER_AREA`, the one to shrink with.
//!
//! OpenCV does not run one algorithm: which one it picks depends on the build and on the picture. The
//! [`ResizeCompat`] modes name the behaviours worth reproducing byte for byte:
//!
//! - [`ResizeCompat::Portable`] is OpenCV's own generic code: positions in `f32`, 11-bit weights, a horizontal
//!   pass followed by a vertical one. It is what an x86_64 build or a build without hardware-abstraction
//!   libraries produces.
//! - [`ResizeCompat::KleidiCv`] is what Homebrew and other Apple-silicon builds of OpenCV do by default: the
//!   KleidiCV kernels (15-bit weights, both passes rounded to 8 bits, positions that depend on the vector
//!   block a byte falls in), with the Carotene kernels and the generic code for the sizes KleidiCV declines.
//!   It reproduces the default (multi-threaded) behaviour of OpenCV.
//!
//! - [`ResizeCompat::Exact`] is not `INTER_LINEAR` but `INTER_LINEAR_EXACT`, whose bytes are the same in every
//!   build of OpenCV.
//!
//! All modes share the same entry points; only the bytes differ.

mod area;
mod cache;
mod carotene;
mod exact;
mod generic;
mod kleidi;
#[cfg(feature = "parallel")]
#[cfg_attr(
    not(all(not(feature = "apple-pool"), target_vendor = "apple")),
    allow(dead_code)
)]
pub(crate) mod linger;
mod plan;
mod simd;

#[doc(hidden)]
pub use exact::exact_axis;
#[doc(hidden)]
pub use generic::portable_axis;

use image::{ImageBuffer, Pixel};
use simd::OutBuf;

/// Output elements below which a resize runs on the calling thread. The kernels take tens of microseconds for a
/// small picture, so the pool that spins (Apple) pays from 16 K elements. A rayon pool has to wake its threads:
/// that pays from 128 K elements on Apple targets and from 32 K elsewhere.
#[cfg_attr(not(feature = "parallel"), allow(dead_code))]
const PARALLEL_MIN_ELEMENTS: usize = if cfg!(all(
    feature = "apple-pool",
    feature = "parallel",
    target_vendor = "apple"
)) {
    1 << 14
} else if cfg!(target_vendor = "apple") {
    1 << 17
} else {
    1 << 15
};

/// Output elements below which a resize outside Apple targets is split in one band per thread: a short call does
/// not amortise more, and with fewer bands than threads it stays far behind a pool whose threads are spinning.
#[cfg(all(feature = "parallel", not(target_vendor = "apple")))]
const STRIPES_FROM: usize = 1 << 18;

/// The most stripes a resize is cut in on Apple targets. A stripe is about 32 KB of output until the output passes
/// 48 of them (1.5 MB) and then grows instead: a 4K picture halved to three channels, which is bound by the
/// memory, took 2 to 5 % less time in 48 stripes than in 128 on a 3-processor runner, with either pool, and no
/// larger output measured took more (24 stripes were level, 12 and 384 slower).
#[cfg(all(feature = "parallel", target_vendor = "apple"))]
const MAX_STRIPES: usize = 48;

/// Rows that make one row of the Apple pool, which cuts 32 KB stripes (128 at most) by itself: one, until that
/// would be more than [`MAX_STRIPES`] stripes.
#[cfg(all(feature = "parallel", feature = "apple-pool", target_vendor = "apple"))]
fn grouped_rows(len: usize, row_len: usize) -> usize {
    if row_len == 0 || (len >> 15) <= MAX_STRIPES {
        return 1;
    }
    (len / row_len).div_ceil(MAX_STRIPES)
}

/// Gives a closure the signature of a band kernel (the compiler does not infer the lifetimes of one).
#[cfg(all(feature = "parallel", feature = "apple-pool", target_vendor = "apple"))]
fn band_kernel<G: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync>(kernel: G) -> G {
    kernel
}

/// The bands of the resize kernels. On Apple targets they are stripes of about 32 KB, at most [`MAX_STRIPES`]: on
/// the Apple pool, or else on the rayon pool, where every thread takes the next stripe that is left
/// ([`OutBuf::claimed`]). Outside them a small picture gets one band per thread and a larger one eight.
pub(crate) fn for_each_band<'a, F>(mut out: OutBuf<'a>, row_len: usize, work: F) -> &'a mut [u8]
where
    F: for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync,
{
    // Asking for the number of threads starts rayon's global pool, which the program may still want to set up: a small
    // resize outside a pool does not ask. Unit tests force bands on small pictures.
    #[cfg(feature = "parallel")]
    let may_split =
        cfg!(test) || out.len() >= PARALLEL_MIN_ELEMENTS || crate::rows::on_pool_thread();
    #[cfg(feature = "parallel")]
    if may_split && rayon::current_num_threads() > 1 {
        #[cfg(all(feature = "apple-pool", target_vendor = "apple"))]
        {
            let group = grouped_rows(out.len(), row_len);
            let grouped = band_kernel(|first, band| work(first * group, band));
            return crate::bands::for_each_short_band(
                PARALLEL_MIN_ELEMENTS,
                out,
                group * row_len,
                grouped,
            );
        }
        #[cfg(not(all(feature = "apple-pool", target_vendor = "apple")))]
        {
            #[cfg(target_vendor = "apple")]
            let bands = (out.len() >> 15).clamp(1, MAX_STRIPES);
            #[cfg(target_vendor = "apple")]
            if row_len > 0 && out.len() >= PARALLEL_MIN_ELEMENTS {
                let rows = (out.len() / row_len).div_ceil(bands);
                let done = out.claimed(row_len, rows, &work);
                linger::stay_awake();
                return done;
            }
            #[cfg(not(target_vendor = "apple"))]
            let bands = rayon::current_num_threads() * if out.len() < STRIPES_FROM { 1 } else { 8 };
            // Below the threshold this is one band, unless a test forces the bands on a small picture.
            return out.spread(PARALLEL_MIN_ELEMENTS, row_len, bands, &work);
        }
    }
    // One thread (no `parallel`, or a pool of one): no bands, and none of the machinery that splits them.
    let _ = row_len;
    let (start, len) = (out.as_mut_ptr().cast_const(), out.len());
    let done = work(0, out);
    assert!(done.as_ptr() == start && done.len() == len);
    done
}

/// Which OpenCV the output of [`resize`] must match byte for byte.
///
/// The two behaviours differ by up to a few levels on the same picture, so a caller picks the one that
/// matches the OpenCV it compares against (or feeds, for example a feature detector tuned on its output).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResizeCompat {
    /// OpenCV's own generic code, as built on x86_64 and in plain builds.
    Portable,
    /// OpenCV 5.1 as Homebrew builds it for Apple silicon: KleidiCV, Carotene, then the generic code, with the
    /// default number of threads.
    KleidiCv,
    /// `cv::resize(..., INTER_LINEAR_EXACT)`, the same on every platform. `cv::ORB` builds its pyramid with it.
    Exact,
}

/// Resizes `image` to `width x height` with bilinear interpolation, like `cv::resize(..., INTER_LINEAR)`.
///
/// The output is byte-identical to OpenCV 5.1 in the chosen [`ResizeCompat`] mode. The destination size is
/// given in pixels (the `dsize` form of OpenCV); a result of the source size is a copy. Pictures of one to
/// four 8-bit channels (`Luma`, `LumaA`, `Rgb`, `Rgba`) are accepted. With the `parallel` feature, large
/// outputs are computed on the rayon pool; the bytes do not depend on the number of threads.
///
/// # Panics
///
/// If the source or the destination has a zero side, or the pixel type has more than 4 channels.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};
///
/// let image = GrayImage::from_fn(8, 8, |x, _| Luma([(x * 30) as u8]));
/// let half = resize(&image, 4, 4, ResizeCompat::Portable);
/// assert_eq!(half.dimensions(), (4, 4));
/// // A shrink by exactly two averages 2x2 blocks: (0 + 30 + 0 + 30 + 2) / 4.
/// assert_eq!(half.get_pixel(0, 0).0, [15]);
/// ```
#[must_use]
pub fn resize<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    width: u32,
    height: u32,
    compat: ResizeCompat,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (source, target) = checked(image, (width, height));
    let data = simd::filled(target.width * target.height * source.channels, |out| {
        resize_raw(source, out, target, compat)
    });
    ImageBuffer::from_raw(width, height, data).expect("the buffer holds width * height pixels")
}

/// [`resize`] into every pixel of an existing picture, whose size is the destination size; reusing `out`
/// saves the allocation and the zeroing of a new picture.
///
/// # Panics
///
/// If the source or `out` has a zero side, or the pixel type has more than 4 channels.
///
/// # Examples
///
/// ```
/// use image::{RgbImage, Rgb};
/// use oxipix_imgproc::geometry::resize::{ResizeCompat, resize_into};
///
/// let image = RgbImage::from_pixel(5, 5, Rgb([10, 20, 30]));
/// let mut out = RgbImage::new(9, 7);
/// resize_into(&image, &mut out, ResizeCompat::KleidiCv);
/// assert!(out.pixels().all(|p| p.0 == [10, 20, 30]));
/// ```
pub fn resize_into<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    out: &mut ImageBuffer<P, Vec<u8>>,
    compat: ResizeCompat,
) where
    P: Pixel<Subpixel = u8>,
{
    let (source, target) = checked(image, (out.width(), out.height()));
    simd::write_into(out, |buf| resize_raw(source, buf, target, compat));
}

/// Resizes `image` to `width x height` by averaging the source area under each pixel, like
/// `cv::resize(..., INTER_AREA)`.
///
/// Use it to shrink: [`resize`] reads at most four source pixels per output pixel, so fine detail aliases or gets
/// lost once a picture shrinks by more than two. Any ratio is accepted, also a different one per axis. Where an axis
/// grows, `INTER_AREA` blends only the pixels that straddle two source pixels, which looks blocky; prefer
/// [`resize`] there.
///
/// The output equals OpenCV 5.1 on x86_64 byte for byte, whatever platform this runs on and with any number of
/// threads. OpenCV's own arm64 builds differ from its x86_64 one, and so from this function, by at most one level:
/// at fractional ratios, where they fuse multiply and add, so a mean next to a half can round the other way (up to 2
/// bytes in 1000 in what was measured, at a ratio of 3/10), and when a two-channel picture is halved, where they
/// round halves up instead of to even (one byte in eight).
///
/// One case differs on purpose: when both ratios are whole and a block has more than 8 421 504 pixels (about
/// 2900x2900 averaged into one pixel), the 32-bit sum of OpenCV can overflow and give a wrong level. This function
/// returns the mean.
///
/// # Panics
///
/// If the source or the destination has a zero side, or the pixel type has more than 4 channels.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::geometry::resize::resize_area;
///
/// // One bright column in five keeps its share of the light at any size.
/// let image = GrayImage::from_fn(20, 10, |x, _| Luma([if x % 5 == 0 { 250 } else { 0 }]));
/// let small = resize_area(&image, 4, 2);
/// assert!(small.pixels().all(|p| p.0 == [50]));
/// ```
#[must_use]
pub fn resize_area<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    width: u32,
    height: u32,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (source, target) = checked(image, (width, height));
    let data = simd::filled(target.width * target.height * source.channels, |out| {
        area::resize_into(source, out, target)
    });
    ImageBuffer::from_raw(width, height, data).expect("the buffer holds width * height pixels")
}

/// [`resize_area`] into every pixel of an existing picture, whose size is the destination size.
///
/// # Panics
///
/// If the source or `out` has a zero side, or the pixel type has more than 4 channels.
///
/// # Examples
///
/// ```
/// use image::{Rgba, RgbaImage};
/// use oxipix_imgproc::geometry::resize::resize_area_into;
///
/// let page = RgbaImage::from_pixel(50, 40, Rgba([250, 240, 230, 255]));
/// let mut thumbnail = RgbaImage::new(17, 13);
/// resize_area_into(&page, &mut thumbnail);
/// assert!(thumbnail.pixels().all(|p| p.0 == [250, 240, 230, 255]));
/// ```
pub fn resize_area_into<P>(image: &ImageBuffer<P, Vec<u8>>, out: &mut ImageBuffer<P, Vec<u8>>)
where
    P: Pixel<Subpixel = u8>,
{
    let (source, target) = checked(image, (out.width(), out.height()));
    simd::write_into(out, |buf| area::resize_into(source, buf, target));
}

/// The source picture and the destination size, after the checks of the entry points.
fn checked<P: Pixel<Subpixel = u8>>(
    image: &ImageBuffer<P, Vec<u8>>,
    (width, height): (u32, u32),
) -> (Picture<'_>, Size) {
    let source = Size {
        width: image.width() as usize,
        height: image.height() as usize,
    };
    let target = Size {
        width: width as usize,
        height: height as usize,
    };
    assert!(
        source.width > 0 && source.height > 0 && target.width > 0 && target.height > 0,
        "resize needs pictures with at least one pixel"
    );
    let channels = usize::from(P::CHANNEL_COUNT);
    assert!(
        (1..=4).contains(&channels),
        "resize takes pictures of 1 to 4 channels"
    );
    let picture = Picture {
        data: image,
        size: source,
        channels,
    };
    (picture, target)
}

/// Width and height in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Size {
    pub(crate) width: usize,
    pub(crate) height: usize,
}

/// A source picture: interleaved bytes, its size and its channel count (1 to 4).
#[derive(Clone, Copy)]
pub(crate) struct Picture<'a> {
    pub(crate) data: &'a [u8],
    pub(crate) size: Size,
    pub(crate) channels: usize,
}

/// The kernel that OpenCV runs for a resize, as far as it can be told from the sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Route {
    Copy,
    Half,
    Upscale,
    Kleidi,
    Carotene,
    Generic,
    Exact,
}

/// Picks the kernel for a source and destination size.
pub(crate) fn route(channels: usize, s: Size, d: Size, compat: ResizeCompat) -> Route {
    if s == d {
        Route::Copy
    } else if s.width == 2 * d.width && s.height == 2 * d.height {
        Route::Half
    } else if compat == ResizeCompat::Exact {
        Route::Exact
    } else if compat == ResizeCompat::Portable {
        Route::Generic
    } else if kleidi::exact_upscale(channels, s, d) {
        Route::Upscale
    } else if kleidi::accepts(channels, s, d) {
        Route::Kleidi
    } else if carotene::accepts(channels, s, d) {
        Route::Carotene
    } else {
        Route::Generic
    }
}

/// Resizes `source` into `out`, `target` pixels of the same channel count.
pub(crate) fn resize_raw<'a>(
    source: Picture,
    out: OutBuf<'a>,
    target: Size,
    compat: ResizeCompat,
) -> &'a mut [u8] {
    match route(source.channels, source.size, target, compat) {
        Route::Copy => simd::copy_from_slice(out, source.data),
        Route::Half => average_2x2(source, out),
        Route::Upscale => kleidi::exact_upscale_into(source, out, target),
        Route::Kleidi => kleidi::resize_into(source, out, target),
        Route::Carotene => carotene::resize_into(source, out, target),
        Route::Generic => generic::resize_into(source, out, target),
        Route::Exact => exact::resize_into(source, out, target),
    }
}

/// Exact shrink by two: `(p00 + p01 + p10 + p11 + 2) >> 2` per channel.
fn average_2x2<'a>(source: Picture, out: OutBuf<'a>) -> &'a mut [u8] {
    let row_len = source.size.width / 2 * source.channels;
    let stride = source.size.width * source.channels;
    for_each_band(out, row_len, |first, band| {
        let rows = band.len() / row_len;
        let src = &source.data[2 * first * stride..][..2 * rows * stride];
        simd::average_band(src, stride, source.channels, band)
    })
}

/// The scalar definition of [`simd::average_rows`]: one output row of [`average_2x2`] from two source rows.
pub(crate) fn average_scalar<'a>(
    top: &[u8],
    bottom: &[u8],
    channels: usize,
    row: OutBuf<'a>,
) -> &'a mut [u8] {
    match channels {
        1 => average_pixels::<1>(top, bottom, row),
        2 => average_pixels::<2>(top, bottom, row),
        3 => average_pixels::<3>(top, bottom, row),
        _ => average_pixels::<4>(top, bottom, row),
    }
}

fn average_pixels<'a, const C: usize>(top: &[u8], bottom: &[u8], row: OutBuf<'a>) -> &'a mut [u8] {
    let top = top.as_chunks::<C>().0.as_chunks::<2>().0;
    let bottom = bottom.as_chunks::<C>().0.as_chunks::<2>().0;
    row.fill_chunks::<C>(|x, o| {
        let (t, b) = (&top[x], &bottom[x]);
        for c in 0..C {
            let sum =
                u16::from(t[0][c]) + u16::from(t[1][c]) + u16::from(b[0][c]) + u16::from(b[1][c]);
            o[c] = ((sum + 2) >> 2) as u8;
        }
    })
}

/// Reusable horizontally-resampled source rows: the two rows an output row blends, kept while the next output
/// row needs them again (an upscale reuses each source row several times, a shrink once).
pub(crate) struct RowCache<T> {
    ids: [usize; 2],
    rows: [Vec<T>; 2],
}

impl<T: Copy + Default> RowCache<T> {
    /// A cache of two rows of `len` elements.
    pub(crate) fn new(len: usize) -> Self {
        Self {
            ids: [usize::MAX; 2],
            rows: [vec![T::default(); len], vec![T::default(); len]],
        }
    }

    /// The resampled source rows `first` and `second`, computing the missing ones with `fill(row, buffer)`.
    pub(crate) fn pair(
        &mut self,
        first: usize,
        second: usize,
        mut fill: impl FnMut(usize, &mut [T]),
    ) -> (&[T], &[T]) {
        let a = self.slot(first, usize::MAX, &mut fill);
        let b = self.slot(second, self.ids[a], &mut fill);
        (&self.rows[a], &self.rows[b])
    }

    /// The slot holding `row`, filling one that does not hold `keep` when it is missing.
    fn slot(&mut self, row: usize, keep: usize, fill: &mut impl FnMut(usize, &mut [T])) -> usize {
        if let Some(found) = self.ids.iter().position(|id| *id == row) {
            return found;
        }
        let victim = usize::from(self.ids[0] == keep);
        fill(row, &mut self.rows[victim]);
        self.ids[victim] = row;
        victim
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn size(width: usize, height: usize) -> Size {
        Size { width, height }
    }

    #[rstest]
    #[case(1, size(8, 6), size(8, 6), ResizeCompat::KleidiCv, Route::Copy)]
    #[case(3, size(8, 6), size(4, 3), ResizeCompat::Portable, Route::Half)]
    #[case(1, size(8, 6), size(4, 3), ResizeCompat::KleidiCv, Route::Half)]
    #[case(1, size(64, 48), size(128, 96), ResizeCompat::KleidiCv, Route::Upscale)]
    #[case(1, size(64, 48), size(100, 75), ResizeCompat::KleidiCv, Route::Kleidi)]
    #[case(1, size(64, 48), size(100, 75), ResizeCompat::Portable, Route::Generic)]
    #[case(1, size(64, 48), size(100, 75), ResizeCompat::Exact, Route::Exact)]
    #[case(
        1,
        size(201, 31),
        size(22, 17),
        ResizeCompat::KleidiCv,
        Route::Carotene
    )]
    #[case(3, size(201, 31), size(22, 17), ResizeCompat::KleidiCv, Route::Generic)]
    fn the_route_follows_the_sizes(
        #[case] channels: usize,
        #[case] source: Size,
        #[case] target: Size,
        #[case] compat: ResizeCompat,
        #[case] want: Route,
    ) {
        assert_eq!(route(channels, source, target, compat), want);
    }

    #[test]
    fn the_cache_reuses_rows_and_keeps_the_other_one() {
        let mut cache = RowCache::<u8>::new(1);
        let fill = |row: usize, buf: &mut [u8]| buf[0] = row as u8;
        for (a, b) in [(0, 1), (1, 2), (2, 2), (2, 3), (1, 3), (0, 0)] {
            let (x, y) = cache.pair(a, b, fill);
            assert_eq!((x[0], y[0]), (a as u8, b as u8));
        }
    }

    #[test]
    fn halving_averages_blocks_in_every_channel_count() {
        for channels in 1..=4usize {
            let data: Vec<u8> = (0..4 * 2 * channels).map(|i| (i * 7) as u8).collect();
            let source = Picture {
                data: &data,
                size: size(4, 2),
                channels,
            };
            let out = simd::filled(2 * channels, |buf| {
                resize_raw(source, buf, size(2, 1), ResizeCompat::Portable)
            });
            let at = |x: usize, y: usize, c: usize| u16::from(data[(y * 4 + x) * channels + c]);
            for (i, v) in out.iter().enumerate() {
                let (x, c) = (i / channels, i % channels);
                let sum =
                    at(2 * x, 0, c) + at(2 * x + 1, 0, c) + at(2 * x, 1, c) + at(2 * x + 1, 1, c);
                assert_eq!(u16::from(*v), (sum + 2) >> 2);
            }
        }
    }

    #[test]
    fn the_vector_average_matches_the_scalar_one() {
        for channels in 1..=4usize {
            for pixels in (0..90).chain([333]) {
                let noise = |seed: u32| {
                    crate::testing::noise((pixels * 2 * channels) as u32, 1, seed).into_raw()
                };
                let (top, bottom) = (noise(1), noise(2));
                let (mut fast, mut slow) = (vec![0; pixels * channels], vec![1; pixels * channels]);
                simd::write_into(&mut fast, |buf| {
                    simd::average_rows(&top, &bottom, channels, buf)
                });
                simd::write_into(&mut slow, |buf| {
                    average_scalar(&top, &bottom, channels, buf)
                });
                assert_eq!(fast, slow, "{channels} channels {pixels} pixels");
            }
        }
    }

    #[test]
    fn uniform_pictures_stay_uniform_on_every_route() {
        let sizes = [
            (31, 29, 11, 17),
            (31, 29, 70, 60),
            (64, 48, 128, 96),
            (64, 48, 32, 24),
            (40, 20, 40, 20),
        ];
        let modes = [
            ResizeCompat::Portable,
            ResizeCompat::KleidiCv,
            ResizeCompat::Exact,
        ];
        for compat in modes {
            for channels in 1..=4usize {
                for (sw, sh, dw, dh) in sizes {
                    let data = vec![123u8; sw * sh * channels];
                    let source = Picture {
                        data: &data,
                        size: size(sw, sh),
                        channels,
                    };
                    let out = simd::filled(dw * dh * channels, |buf| {
                        resize_raw(source, buf, size(dw, dh), compat)
                    });
                    assert!(
                        out.iter().all(|v| *v == 123),
                        "{compat:?} {channels} {sw}x{sh} -> {dw}x{dh}"
                    );
                }
            }
        }
    }

    #[test]
    fn pictures_of_every_pixel_type_resize_to_the_requested_size() {
        use image::{Luma, LumaA, Rgb, Rgba};
        let luma = ImageBuffer::<Luma<u8>, _>::from_pixel(9, 7, Luma([5]));
        let alpha = ImageBuffer::<LumaA<u8>, _>::from_pixel(9, 7, LumaA([5, 6]));
        let rgb = ImageBuffer::<Rgb<u8>, _>::from_pixel(9, 7, Rgb([5, 6, 7]));
        let rgba = ImageBuffer::<Rgba<u8>, _>::from_pixel(9, 7, Rgba([5, 6, 7, 8]));
        assert_eq!(
            resize(&luma, 4, 5, ResizeCompat::Portable).dimensions(),
            (4, 5)
        );
        assert_eq!(
            resize(&alpha, 12, 3, ResizeCompat::KleidiCv).dimensions(),
            (12, 3)
        );
        assert_eq!(resize(&rgb, 9, 7, ResizeCompat::KleidiCv), rgb);
        assert_eq!(
            resize(&rgba, 18, 14, ResizeCompat::Portable)
                .get_pixel(3, 3)
                .0,
            [5, 6, 7, 8]
        );
    }

    #[test]
    fn resizing_into_a_picture_gives_the_same_bytes_as_a_new_one() {
        let image =
            image::RgbImage::from_fn(13, 9, |x, y| image::Rgb([x as u8 * 9, y as u8 * 7, 40]));
        for compat in [ResizeCompat::Portable, ResizeCompat::KleidiCv] {
            let mut out = image::RgbImage::new(7, 5);
            resize_into(&image, &mut out, compat);
            assert_eq!(out, resize(&image, 7, 5, compat));
        }
    }

    #[test]
    #[should_panic(expected = "at least one pixel")]
    fn an_empty_destination_panics() {
        let image = image::GrayImage::new(2, 2);
        let _ = resize(&image, 0, 3, ResizeCompat::Portable);
    }
}
