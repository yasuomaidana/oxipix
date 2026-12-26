//! The KleidiCV bilinear kernels of OpenCV 5.1 on Apple silicon, reproduced byte for byte.
//!
//! The horizontal positions depend on where an output byte falls in the blocks the kernel produces, so they
//! are precomputed once per resize as a [`Plan`]. The blend is `a + (((b - a) * w + 16384) >> 15)`, done
//! horizontally on each source row used and then vertically between two rows, each time rounded to 8 bits.
//! The row blends run on vectors (see [`super::simd`]); the functions here are their scalar definition.

use super::for_each_band;
#[cfg(any(test, not(target_arch = "aarch64")))]
use super::plan::Plan;
use super::plan::{Block, VerticalIter};
use super::simd::{self, OutBuf};
use super::{Picture, Size};

/// Whether KleidiCV takes a resize of `channels`-channel pictures (other than copies).
pub(crate) fn accepts(channels: usize, s: Size, d: Size) -> bool {
    if s.width == 2 * d.width && s.height == 2 * d.height {
        return true;
    }
    if exact_upscale(channels, s, d) {
        return true;
    }
    if d.width >= s.width {
        return s.width * channels >= 16;
    }
    let wide = if 2 * d.width >= s.width && channels != 3 {
        16
    } else {
        32
    };
    3 * d.width >= s.width && d.width * channels >= 8 && s.width * channels >= wide
}

/// Single-channel pictures enlarged by exactly 2 or 4 have a dedicated kernel.
pub(crate) fn exact_upscale(channels: usize, s: Size, d: Size) -> bool {
    channels == 1
        && [2, 4]
            .iter()
            .any(|f| d.width == f * s.width && d.height == f * s.height)
}

/// Resizes a single-channel picture enlarged by exactly 2 or 4 with one rounding per pixel.
///
/// Both blends are in units of `1 / unit` with `unit = 2 * factor`: a row of vertical blends is made first
/// (`v = (unit - b) * top + b * bottom`, at most 255 * 8), then each output column blends two of its entries.
pub(crate) fn exact_upscale_into<'a>(
    source: Picture,
    out: OutBuf<'a>,
    target: Size,
) -> &'a mut [u8] {
    let factor = target.width / source.size.width;
    let unit = 2 * factor as u32;
    let (shift, half_unit) = (unit.trailing_zeros(), i64::from(unit) / 2);
    let last = source.size.height as i64 - 1;
    let width = source.size.width;
    #[cfg(target_arch = "aarch64")]
    let scratch_len = if factor == 2 && width >= 16 { 0 } else { width };
    #[cfg(not(target_arch = "aarch64"))]
    let scratch_len = width;
    for_each_band(out, target.width, |first, band| {
        let mut vertical = vec![0u16; scratch_len];
        band.write_rows(target.width, |k, row| {
            let (y0, y1, b) = upscale_tap(first + k, last, shift, half_unit, unit);
            let top = &source.data[y0 * width..][..width];
            let bottom = &source.data[y1 * width..][..width];
            let weights = ((unit - b) as u16, b as u16);
            simd::upscale_row(top, bottom, weights, factor, &mut vertical, row)
        })
    })
}

/// `v[x] = w0 * top[x] + w1 * bottom[x]` for the columns `range`: the row of vertical blends of an enlargement.
pub(crate) fn vertical_blend(
    (top, bottom): (&[u8], &[u8]),
    (w0, w1): (u16, u16),
    range: std::ops::Range<usize>,
    v: &mut [u16],
) {
    for ((v, t), u) in v[range.clone()]
        .iter_mut()
        .zip(&top[range.clone()])
        .zip(&bottom[range])
    {
        *v = w0 * u16::from(*t) + w1 * u16::from(*u);
    }
}

/// Source row pair and second-row weight in units of `1 / unit` for output row `i`.
#[inline(always)]
fn upscale_tap(i: usize, last: i64, shift: u32, factor: i64, unit: u32) -> (usize, usize, u32) {
    let p = (2 * i as i64 + 1 - factor).clamp(0, last << shift) as u64;
    let first = (p >> shift) as usize;
    (
        first,
        (first + 1).min(last as usize),
        (p as u32) & (unit - 1),
    )
}

/// Output byte `i` of [`upscale_columns_scalar`].
#[inline(always)]
pub(crate) fn upscale_column(v: &[u16], factor: usize, i: usize) -> u8 {
    let unit = 2 * factor;
    let p = (2 * i + 1).saturating_sub(factor).min((v.len() - 1) * unit);
    let (x0, a) = (p / unit, p % unit);
    let x1 = (x0 + 1).min(v.len() - 1);
    let sum = (unit - a) * usize::from(v[x0]) + a * usize::from(v[x1]);
    ((sum + unit * unit / 2) / (unit * unit)) as u8
}

#[cfg(any(test, not(target_arch = "aarch64")))]
/// The scalar definition of [`simd::upscale_columns`]: every output byte of a row of vertical blends `v`.
pub(crate) fn upscale_columns_scalar<'a>(
    v: &[u16],
    factor: usize,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    out.fill_chunks::<1>(|i, o| o[0] = upscale_column(v, factor, i))
}

/// `a + (((b - a) * w + 16384) >> 15)`.
#[inline(always)]
pub(crate) fn lerp(a: u8, b: u8, w: u16) -> u8 {
    let delta = i32::from(b) - i32::from(a);
    (i32::from(a) + ((delta * i32::from(w) + 16384) >> 15)) as u8
}

#[cfg(any(test, not(target_arch = "aarch64")))]
/// The scalar definition of [`simd::gather_row`]: every block of `plan` applied to the source row `row`.
pub(crate) fn gather_scalar(row: &[u8], plan: &Plan, out: &mut [u8]) {
    for segment in &plan.segments {
        match segment {
            super::plan::Segment::Loose(block) => loose_block(row, block, out),
            super::plan::Segment::Tables {
                regs, len, tables, ..
            } => {
                let bytes = 16 * regs;
                for table in tables {
                    let bytes_out = &mut out[table.out as usize..][..*len];
                    let window = &row[table.base as usize..][..bytes];
                    let look = |i: u8| window.get(usize::from(i)).copied().unwrap_or(0);
                    for (k, o) in bytes_out.iter_mut().enumerate() {
                        let l = table.left[k];
                        let r = l.saturating_add(plan.channels);
                        *o = lerp(look(l), look(r), table.weight[k] as u16);
                    }
                }
            }
        }
    }
}

/// One block applied the long way into `out[..block.len]`.
pub(crate) fn loose_bytes(row: &[u8], block: &Block, out: &mut [u8]) {
    let at = |i: u32| row.get(i as usize).copied().unwrap_or(0);
    for (k, o) in out[..block.len].iter_mut().enumerate() {
        *o = lerp(at(block.left[k]), at(block.right[k]), block.weight[k]);
    }
}

/// One block applied the long way: `lerp` of the bytes at the absolute source elements of the block.
pub(crate) fn loose_block(row: &[u8], block: &Block, out: &mut [u8]) {
    loose_bytes(row, block, &mut out[block.out..][..block.len]);
}

/// The scalar definition of [`simd::blend_rows`]: `lerp(a, b, w)` of two rows.
pub(crate) fn blend_scalar<'a>(a: &[u8], b: &[u8], w: u16, out: OutBuf<'a>) -> &'a mut [u8] {
    let (a, b) = (&a[..out.len()], &b[..out.len()]);
    out.fill_chunks::<1>(|i, o| o[0] = lerp(a[i], b[i], w))
}

/// Copies a single duplicated source row `r0 == r1` into `row`, gathering it if not yet cached.
#[inline(always)]
fn copy_single_row<'a>(
    src: &[u8],
    plan: &super::plan::Plan,
    r0: usize,
    (s0, s1): (&mut [u8], &mut [u8]),
    ids: &mut [usize; 2],
    row: OutBuf<'a>,
) -> &'a mut [u8] {
    let idx = if let Some(p) = ids.iter().position(|&id| id == r0) {
        p
    } else {
        simd::gather_row(src, plan, s0);
        ids[0] = r0;
        0
    };
    let cached = if idx == 0 { s0 } else { s1 };
    simd::copy_from_slice(row, cached)
}

/// Produces one output row `row` from `(r0, r1, w)` using the two-row cache `(s0, s1)`.
#[inline(always)]
fn step_row<'a>(
    source: Picture,
    stride: usize,
    plan: &super::plan::Plan,
    (r0, r1, w): (usize, usize, u16),
    (s0, s1): (&mut [u8], &mut [u8]),
    ids: &mut [usize; 2],
    row: OutBuf<'a>,
) -> &'a mut [u8] {
    let src = |r: usize| &source.data[r * stride..][..stride];
    if r0 == r1 {
        return copy_single_row(src(r0), plan, r0, (s0, s1), ids, row);
    }
    let Some(a) = ids.iter().position(|&id| id == r0) else {
        let out = simd::gather_pair_and_blend(src(r0), src(r1), plan, s0, s1, w, row);
        *ids = [usize::MAX, r1];
        return out;
    };
    let (top, bot) = if a == 0 { (s0, s1) } else { (s1, s0) };
    if ids[1 - a] == r1 {
        simd::blend_rows(top, bot, w, row)
    } else {
        let out = simd::gather_and_blend(src(r1), plan, top, bot, w, row);
        ids[1 - a] = r1;
        out
    }
}

/// Resizes `source` into `out` the way KleidiCV does.
pub(crate) fn resize_into<'a>(source: Picture, out: OutBuf<'a>, target: Size) -> &'a mut [u8] {
    let row_len = target.width * source.channels;
    let stride = source.size.width * source.channels;
    let plan = super::cache::plan(source.channels, source.size.width, target.width);
    for_each_band(out, row_len, |first, band| {
        let rows = band.len() / row_len;
        with_cache(2 * row_len, |buf| {
            let (s0, s1) = buf.split_at_mut(row_len);
            let mut ids = [usize::MAX; 2];
            let mut viter = VerticalIter::new(source.size.height, target.height, first, rows);
            band.write_row_pairs(row_len, |_, rows_out| {
                let tap = viter.next().expect("row tap");
                if rows_out.len() == row_len {
                    return step_row(source, stride, &plan, tap, (s0, s1), &mut ids, rows_out);
                }
                let next = viter.next().expect("row tap");
                // Two rows that each gather a pair of source rows of their own: one pass over the tables.
                let apart = tap.0 != tap.1
                    && next.0 != next.1
                    && next.0 != tap.1
                    && !ids.contains(&tap.0)
                    && !ids.contains(&next.0);
                if apart {
                    let src = |r: usize| &source.data[r * stride..][..stride];
                    let rows = [src(tap.0), src(tap.1), src(next.0), src(next.1)];
                    ids[1] = next.1;
                    ids[0] = usize::MAX;
                    return simd::gather_quad_and_blend(
                        rows,
                        &plan,
                        (&mut *s0, &mut *s1),
                        (tap.2, next.2),
                        rows_out,
                    );
                }
                rows_out.write_two(row_len, |first, second| {
                    let a = step_row(
                        source,
                        stride,
                        &plan,
                        tap,
                        (&mut *s0, &mut *s1),
                        &mut ids,
                        first,
                    );
                    let b = step_row(source, stride, &plan, next, (s0, s1), &mut ids, second);
                    (a, b)
                })
            })
        })
    })
}

/// Runs `f` on `len` zeroed bytes: on the stack when they fit (and only as many bytes of it as the row needs).
fn with_cache<R>(len: usize, f: impl FnOnce(&mut [u8]) -> R) -> R {
    if len <= 512 {
        f(&mut [0u8; 512][..len])
    } else if len <= 2048 {
        f(&mut [0u8; 2048][..len])
    } else {
        f(&mut vec![0u8; len])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::resize::plan::Plan;
    use crate::testing::noise;
    use rstest::rstest;

    fn size(width: usize, height: usize) -> Size {
        Size { width, height }
    }

    /// Pseudo-random bytes.
    fn bytes(len: usize, seed: u32) -> Vec<u8> {
        noise(len as u32, 1, seed).into_raw()
    }

    #[rstest]
    #[case(3, size(8, 8), size(4, 4), true)]
    #[case(1, size(10, 10), size(20, 20), true)]
    #[case(1, size(10, 10), size(40, 40), true)]
    #[case(1, size(10, 10), size(30, 30), false)]
    #[case(1, size(16, 5), size(20, 9), true)]
    #[case(1, size(15, 5), size(20, 9), false)]
    #[case(4, size(4, 5), size(9, 9), true)]
    #[case(3, size(5, 5), size(9, 9), false)]
    #[case(1, size(100, 50), size(50, 70), true)]
    #[case(1, size(48, 50), size(16, 20), true)]
    #[case(1, size(49, 50), size(16, 20), false)]
    #[case(1, size(30, 50), size(7, 20), false)]
    #[case(1, size(40, 50), size(20, 20), true)]
    #[case(3, size(40, 50), size(20, 30), true)]
    #[case(3, size(100, 50), size(20, 30), false)]
    #[case(4, size(33, 50), size(17, 30), true)]
    fn acceptance_follows_the_size_rules(
        #[case] channels: usize,
        #[case] s: Size,
        #[case] d: Size,
        #[case] want: bool,
    ) {
        assert_eq!(accepts(channels, s, d), want);
    }

    #[test]
    fn lerp_rounds_half_up_between_its_ends() {
        assert_eq!(lerp(10, 200, 0), 10);
        assert_eq!(lerp(10, 200, 32767), 200);
        assert_eq!(lerp(200, 10, 16384), 105);
        assert_eq!(lerp(0, 1, 16384), 1);
        assert_eq!(lerp(0, 1, 16383), 0);
    }

    /// `(unit - a) * ...` evaluated directly from the position of every output pixel.
    fn reference_upscale(data: &[u8], (w, h): (usize, usize), factor: usize) -> Vec<u8> {
        let unit = 2 * factor as i64;
        let place = |i: usize, last: usize| {
            let p = (2 * i as i64 + 1 - factor as i64).clamp(0, last as i64 * unit);
            (
                (p / unit) as usize,
                ((p / unit) as usize + 1).min(last),
                p % unit,
            )
        };
        let mut out = Vec::new();
        for y in 0..h * factor {
            let (y0, y1, b) = place(y, h - 1);
            for x in 0..w * factor {
                let (x0, x1, a) = place(x, w - 1);
                let at = |yy: usize, xx: usize| i64::from(data[yy * w + xx]);
                let sum = (unit - b) * ((unit - a) * at(y0, x0) + a * at(y0, x1))
                    + b * ((unit - a) * at(y1, x0) + a * at(y1, x1));
                out.push(((sum + unit * unit / 2) / (unit * unit)) as u8);
            }
        }
        out
    }

    #[rstest]
    #[case(1, 1)]
    #[case(2, 3)]
    #[case(9, 4)]
    #[case(17, 5)]
    #[case(40, 3)]
    #[case(16, 2)]
    #[case(23, 2)]
    #[case(31, 4)]
    #[case(64, 3)]
    fn exact_enlargement_follows_the_formula(#[case] w: usize, #[case] h: usize) {
        for factor in [2, 4] {
            let data = bytes(w * h, 7);
            let source = Picture {
                data: &data,
                size: size(w, h),
                channels: 1,
            };
            let out = simd::filled(w * h * factor * factor, |buf| {
                exact_upscale_into(source, buf, size(w * factor, h * factor))
            });
            assert_eq!(
                out,
                reference_upscale(&data, (w, h), factor),
                "{w}x{h} x{factor}"
            );
        }
    }

    #[test]
    fn upscale_columns_match_their_scalar_definition() {
        for factor in [2, 4] {
            for len in 1..40 {
                let v: Vec<u16> = (0..len).map(|i| (i * 977 % 2041) as u16).collect();
                let fast = simd::filled(len * factor, |b| simd::upscale_columns(&v, factor, b));
                let slow = simd::filled(len * factor, |b| upscale_columns_scalar(&v, factor, b));
                assert_eq!(fast, slow, "factor {factor} len {len}");
            }
        }
    }

    #[test]
    fn blends_match_their_scalar_definition() {
        for len in (0..70).chain([1000]) {
            let (a, b) = (bytes(len, 1), bytes(len, 2));
            for w in [0, 1, 255, 16383, 16384, 20000, 32767] {
                let fast = simd::filled(len, |buf| simd::blend_rows(&a, &b, w, buf));
                let slow = simd::filled(len, |buf| blend_scalar(&a, &b, w, buf));
                assert_eq!(fast, slow, "len {len} weight {w}");
            }
        }
    }

    #[test]
    fn gathers_match_their_scalar_definition_on_every_kind_of_plan() {
        let mut checked = 0;
        for channels in 1..=4 {
            for (sw, dw) in [
                (16, 8),
                (32, 11),
                (64, 53),
                (100, 35),
                (200, 90),
                (48, 16),
                (30, 11),
                (97, 33),
                (40, 40 + 3),
                (16, 17),
                (33, 100),
                (64, 128),
                (100, 130),
                (257, 301),
                (700, 250),
            ] {
                if !accepts(channels, size(sw, 4), size(dw, 4)) {
                    continue;
                }
                let plan = Plan::new(channels, sw, dw);
                let row0 = bytes(sw * channels, sw as u32);
                let row1 = bytes(sw * channels, sw as u32 + 99);
                let (mut fast, mut slow) = (vec![0; dw * channels], vec![0; dw * channels]);
                simd::gather_row(&row0, &plan, &mut fast);
                gather_scalar(&row0, &plan, &mut slow);
                assert_eq!(fast, slow, "{channels} channels {sw} -> {dw}");

                let (mut s0, mut s1) = (vec![0; dw * channels], vec![0; dw * channels]);
                let mut slow1 = vec![0; dw * channels];
                gather_scalar(&row1, &plan, &mut slow1);
                let ref_blend =
                    simd::filled(dw * channels, |b| blend_scalar(&slow, &slow1, 12345, b));

                let mut out_gb = vec![0; dw * channels];
                simd::write_into(&mut out_gb, |b| {
                    simd::gather_and_blend(&row1, &plan, &slow, &mut s1, 12345, b)
                });
                assert_eq!(s1, slow1, "gb cache {channels} {sw}->{dw}");
                assert_eq!(out_gb, ref_blend, "gb out {channels} {sw}->{dw}");

                s1.fill(0);
                let mut out_pb = vec![0; dw * channels];
                simd::write_into(&mut out_pb, |b| {
                    simd::gather_pair_and_blend(&row0, &row1, &plan, &mut s0, &mut s1, 12345, b)
                });
                assert_eq!(s1, slow1, "pb cache {channels} {sw}->{dw}");
                assert_eq!(out_pb, ref_blend, "pb out {channels} {sw}->{dw}");
                checked += 1;
            }
        }
        assert!(checked > 30);
    }

    #[test]
    fn kleidi_resize_covers_single_row_and_wide_heap_buffers() {
        let check = |src: Size, dst: Size, channels: usize, fill: u8| {
            let data = vec![fill; src.width * src.height * channels];
            let out = simd::filled(dst.width * dst.height * channels, |b| {
                resize_into(
                    Picture {
                        data: &data,
                        size: src,
                        channels,
                    },
                    b,
                    dst,
                )
            });
            assert!(out.iter().all(|&v| v == fill));
        };
        // sh = 1 exercises the uncached `r0 == r1` branch.
        check(size(20, 1), size(16, 2), 3, 42);
        // Wide row (`row_len > 1024`) exercises the heap-allocated PairBuf branch.
        check(size(1200, 4), size(1100, 3), 1, 99);
    }

    #[test]
    fn a_row_of_equal_bytes_stays_equal() {
        for channels in 1..=4 {
            for (sw, dw) in [(50, 31), (50, 90), (64, 32), (100, 40)] {
                let plan = Plan::new(channels, sw, dw);
                let row = vec![77u8; sw * channels];
                let mut out = vec![0; dw * channels];
                gather_scalar(&row, &plan, &mut out);
                assert!(out.iter().all(|v| *v == 77), "{channels} {sw} {dw}");
            }
        }
    }
}
