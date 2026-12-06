//! The KleidiCV bilinear kernels of OpenCV 5.1 on Apple silicon, reproduced byte for byte.
//!
//! The horizontal positions depend on where an output byte falls in the blocks the kernel produces, so they
//! are precomputed once per resize as a [`Plan`]. The blend is `a + (((b - a) * w + 16384) >> 15)`, done
//! horizontally on each source row used and then vertically between two rows, each time rounded to 8 bits.
//! The row blends run on vectors (see [`super::simd`]); the functions here are their scalar definition.

use super::for_each_band;
#[cfg(any(test, not(target_arch = "aarch64")))]
use super::plan::Plan;
use super::plan::{Block, vertical};
use super::simd;
use super::{Picture, RowCache, Size};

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
pub(crate) fn exact_upscale_into(source: Picture, out: &mut [u8], target: Size) {
    let factor = target.width / source.size.width;
    let unit = 2 * factor as u32;
    let ys = upscale_axis(source.size.height, target.height, unit);
    let width = source.size.width;
    for_each_band(out, target.width, |first, band| {
        let mut vertical = vec![0u16; width];
        for (k, row) in band.chunks_exact_mut(target.width).enumerate() {
            let (y0, y1, b) = ys[first + k];
            let top = &source.data[y0 * width..][..width];
            let bottom = &source.data[y1 * width..][..width];
            let weights = ((unit - b) as u16, b as u16);
            simd::upscale_row(top, bottom, weights, factor, &mut vertical, row);
        }
    });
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

/// For each output row: the two source rows and the weight of the second in units of `1 / unit`.
///
/// `unit` is a power of two (4 or 8), so a position splits into row and weight with a shift and a mask, which
/// a 512-row picture saves a few microseconds over divisions.
fn upscale_axis(source: usize, target: usize, unit: u32) -> Vec<(usize, usize, u32)> {
    let (shift, factor) = (unit.trailing_zeros(), i64::from(unit) / 2);
    let last = source as i64 - 1;
    (0..target as i64)
        .map(|i| {
            let p = (2 * i + 1 - factor).clamp(0, last << shift) as u64;
            let first = (p >> shift) as usize;
            (
                first,
                (first + 1).min(last as usize),
                (p as u32) & (unit - 1),
            )
        })
        .collect()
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
pub(crate) fn upscale_columns_scalar(v: &[u16], factor: usize, out: &mut [u8]) {
    for (i, o) in out.iter_mut().enumerate() {
        *o = upscale_column(v, factor, i);
    }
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
            super::plan::Segment::Tables { regs, len, tables } => {
                for table in tables {
                    let bytes = &mut out[table.out as usize..][..*len];
                    let window = &row[table.base as usize..][..16 * regs];
                    let look = |i: u8| window.get(usize::from(i)).copied().unwrap_or(0);
                    for (k, o) in bytes.iter_mut().enumerate() {
                        *o = lerp(look(table.left[k]), look(table.right[k]), table.weight[k]);
                    }
                }
            }
        }
    }
}

/// One block applied the long way: `lerp` of the bytes at the absolute source elements of the block.
pub(crate) fn loose_block(row: &[u8], block: &Block, out: &mut [u8]) {
    let at = |i: u32| row.get(i as usize).copied().unwrap_or(0);
    let bytes = &mut out[block.out..][..block.len];
    for (k, o) in bytes.iter_mut().enumerate() {
        *o = lerp(at(block.left[k]), at(block.right[k]), block.weight[k]);
    }
}

/// The scalar definition of [`simd::blend_rows`]: `lerp(a, b, w)` of two rows.
pub(crate) fn blend_scalar(a: &[u8], b: &[u8], w: u16, out: &mut [u8]) {
    for (o, (a, b)) in out.iter_mut().zip(a.iter().zip(b)) {
        *o = lerp(*a, *b, w);
    }
}

/// Resizes `source` into `out` the way KleidiCV does.
pub(crate) fn resize_into(source: Picture, out: &mut [u8], target: Size) {
    let row_len = target.width * source.channels;
    let stride = source.size.width * source.channels;
    let plan = super::cache::plan(source.channels, source.size.width, target.width);
    let rows = vertical(source.size.height, target.height);
    for_each_band(out, row_len, |first, band| {
        let mut cache = RowCache::<u8>::new(row_len);
        for (k, row) in band.chunks_exact_mut(row_len).enumerate() {
            let (r0, r1, w) = rows[first + k];
            let fill = |index: usize, buffer: &mut [u8]| {
                simd::gather_row(&source.data[index * stride..][..stride], &plan, buffer);
            };
            let (top, bottom) = cache.pair(r0, r1, fill);
            simd::blend_rows(top, bottom, w, row);
        }
    });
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
            let mut out = vec![0; w * h * factor * factor];
            exact_upscale_into(source, &mut out, size(w * factor, h * factor));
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
                let (mut fast, mut slow) = (vec![0; len * factor], vec![0; len * factor]);
                simd::upscale_columns(&v, factor, &mut fast);
                upscale_columns_scalar(&v, factor, &mut slow);
                assert_eq!(fast, slow, "factor {factor} len {len}");
            }
        }
    }

    #[test]
    fn blends_match_their_scalar_definition() {
        for len in (0..70).chain([1000]) {
            let (a, b) = (bytes(len, 1), bytes(len, 2));
            for w in [0, 1, 255, 16383, 16384, 20000, 32767] {
                let (mut fast, mut slow) = (vec![0; len], vec![0; len]);
                simd::blend_rows(&a, &b, w, &mut fast);
                blend_scalar(&a, &b, w, &mut slow);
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
                let row = bytes(sw * channels, sw as u32);
                let (mut fast, mut slow) = (vec![0; dw * channels], vec![0; dw * channels]);
                simd::gather_row(&row, &plan, &mut fast);
                gather_scalar(&row, &plan, &mut slow);
                assert_eq!(fast, slow, "{channels} channels {sw} -> {dw}");
                checked += 1;
            }
        }
        assert!(checked > 30);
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
