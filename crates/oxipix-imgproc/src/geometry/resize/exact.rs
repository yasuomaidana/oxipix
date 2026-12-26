//! `INTER_LINEAR_EXACT` of 8-bit pictures: `f64` positions, 8-bit weights, a horizontal pass kept in 16 bits
//! and one rounding after the vertical blend. Unlike `INTER_LINEAR`, every build of OpenCV produces the same
//! bytes; it is what `cv::ORB` builds its pyramid with.

mod columns_first;

use super::for_each_band;
use super::simd::{self, OutBuf};
use super::{Picture, Size};

/// The two source pixels (or rows) of one destination position and the weight of the second, of 256.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tap {
    pub(crate) first: usize,
    pub(crate) second: usize,
    pub(crate) weight: u16,
}

/// The taps of an axis resized from `source` to `target` pixels. Positions outside the picture repeat the edge.
pub(crate) fn taps(source: usize, target: usize) -> Vec<Tap> {
    let scale = 1.0 / (target as f64 / source as f64);
    (0..target)
        .map(|d| {
            let position = scale * (d as f64 + 0.5) - 0.5;
            let index = position.floor();
            let edge = |at| Tap {
                first: at,
                second: at,
                weight: 0,
            };
            if index < 0.0 {
                edge(0)
            } else if index as usize >= source - 1 {
                edge(source - 1)
            } else {
                Tap {
                    first: index as usize,
                    second: index as usize + 1,
                    weight: ((position - index) * 256.0).round_ties_even() as u16,
                }
            }
        })
        .collect()
}

/// The taps of one axis as `[first, second, weight]` words, for the GPU kernel.
#[must_use]
pub fn exact_axis(source: usize, target: usize) -> Vec<u32> {
    taps(source, target)
        .iter()
        .flat_map(|t| [t.first as u32, t.second as u32, u32::from(t.weight)])
        .collect()
}

/// Output elements per block of the table gather.
pub(crate) const BLOCK: usize = 8;

/// Source elements a block may read (four 16-byte registers of `u16`).
pub(crate) const WINDOW: usize = 32;

/// Eight consecutive output elements read from a window of [`WINDOW`] elements of the blended row, so the vector
/// code can pick their sources with two table lookups instead of sixteen loads.
#[derive(Clone, Copy)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub(crate) struct Block {
    /// The first element of the window.
    pub(crate) base: u32,
    /// Byte indices into the window of the first and the second source of each output element (`u16` pairs).
    pub(crate) first: [u8; 2 * BLOCK],
    pub(crate) second: [u8; 2 * BLOCK],
}

/// The columns of an exact resize per output element (pixel and channel), the layout the vector code reads:
/// the elements of the two source pixels and the weight of the second, of 256.
pub(crate) struct Columns {
    pub(crate) first: Vec<u32>,
    pub(crate) second: Vec<u32>,
    pub(crate) weight: Vec<u16>,
    /// The windows of the full blocks, if every one fits (a shrink by more than [`WINDOW`] / [`BLOCK`] does not).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    pub(crate) blocks: Option<Vec<Block>>,
    /// The largest index read plus one, or a whole window past the first element of the last block.
    reach: usize,
}

impl Columns {
    /// The columns of `taps` for `channels`-channel pixels.
    pub(crate) fn new(taps: &[Tap], channels: usize) -> Self {
        let each = |f: &dyn Fn(&Tap, usize) -> u32| -> Vec<u32> {
            taps.iter()
                .flat_map(|t| (0..channels).map(move |c| (t, c)))
                .map(|(t, c)| f(t, c))
                .collect()
        };
        let first = each(&|t, c| (t.first * channels + c) as u32);
        let second = each(&|t, c| (t.second * channels + c) as u32);
        let weight: Vec<u16> = taps
            .iter()
            .flat_map(|t| std::iter::repeat_n(t.weight, channels))
            .collect();
        let blocks: Option<Vec<Block>> = first
            .as_chunks::<BLOCK>()
            .0
            .iter()
            .zip(second.as_chunks::<BLOCK>().0)
            .map(|(f, s)| window(f, s))
            .collect();
        let top = |v: &[u32]| v.iter().max().map_or(0, |m| *m as usize + 1);
        let windows = blocks
            .iter()
            .flatten()
            .map(|b: &Block| b.base as usize + WINDOW)
            .max()
            .unwrap_or(0);
        Self {
            reach: top(&first).max(top(&second)).max(windows),
            first,
            second,
            weight,
            blocks,
        }
    }

    /// Elements of the output row.
    pub(crate) fn len(&self) -> usize {
        self.first.len()
    }

    /// Elements the blended row must hold.
    pub(crate) fn reach(&self) -> usize {
        self.reach
    }
}

/// The window of one block, or `None` if its sources do not fit one.
fn window(first: &[u32], second: &[u32]) -> Option<Block> {
    let all = || first.iter().chain(second);
    let base = *all().min()?;
    if all().any(|e| (*e - base) as usize >= WINDOW) {
        return None;
    }
    let bytes = |sources: &[u32]| {
        let mut out = [0u8; 2 * BLOCK];
        for (pair, e) in out.as_chunks_mut::<2>().0.iter_mut().zip(sources) {
            let at = 2 * (*e - base) as u8;
            pair.copy_from_slice(&[at, at + 1]);
        }
        out
    };
    Some(Block {
        base,
        first: bytes(first),
        second: bytes(second),
    })
}

/// `out[i] = top[i] * (256 - weight) + bottom[i] * weight`, at most `255 * 256`: the vertical blend of two
/// source rows, kept in 16 bits. (Blending the rows before the columns gives the bytes of blending the columns
/// first, which OpenCV does: both are the same integer, rounded once at the end.)
#[cfg(any(test, not(target_arch = "aarch64")))]
pub(crate) fn vertical_scalar(top: &[u8], bottom: &[u8], weight: u16, out: &mut [u16]) {
    for ((o, &a), &b) in out.iter_mut().zip(top).zip(bottom) {
        *o = u16::from(a) * (256 - weight) + u16::from(b) * weight;
    }
}

/// Output element `i` of [`simd::exact_horizontal`]: `(v[first] * (256 - w) + v[second] * w + 32768) >> 16`.
#[inline(always)]
pub(crate) fn element(v: &[u16], columns: &Columns, i: usize) -> u8 {
    let w = u32::from(columns.weight[i]);
    let (a, b) = (
        u32::from(v[columns.first[i] as usize]),
        u32::from(v[columns.second[i] as usize]),
    );
    ((a * (256 - w) + b * w + (1 << 15)) >> 16) as u8
}

/// The scalar definition of [`simd::exact_horizontal`] from output element `from` on.
pub(crate) fn horizontal_scalar<'a>(
    v: &[u16],
    columns: &Columns,
    from: usize,
    out: OutBuf<'a>,
) -> &'a mut [u8] {
    out.fill_chunks::<1>(|i, o| o[0] = element(v, columns, from + i))
}

/// What an exact resize of one size needs besides the pixels: the columns, per element for the table gather and
/// per pixel for the other order, and the taps of the rows.
pub(crate) struct Setup {
    columns: Columns,
    across: Vec<Tap>,
    rows: Vec<Tap>,
}

impl Setup {
    /// The setup of a resize of `channels`-channel pictures from `s` to `d`.
    pub(crate) fn new(channels: usize, s: Size, d: Size) -> Self {
        let across = taps(s.width, d.width);
        Self {
            columns: Columns::new(&across, channels),
            across,
            rows: taps(s.height, d.height),
        }
    }
}

/// What every band of one exact resize reads.
struct Job<'s> {
    source: Picture<'s>,
    setup: &'s Setup,
    /// Bytes of an output row and of a source row.
    row_len: usize,
    stride: usize,
}

impl Job<'_> {
    /// Source row `i`.
    fn line(&self, i: usize) -> &[u8] {
        &self.source.data[i * self.stride..][..self.stride]
    }
}

/// Writes the output rows of a band, the first of which is row `first` of the picture.
type BandKernel = for<'a> fn(&Job, usize, OutBuf<'a>) -> &'a mut [u8];

/// The rows first and then a table gather over the blended row: the order for NEON.
fn rows_first<'a>(job: &Job, first: usize, band: OutBuf<'a>) -> &'a mut [u8] {
    let columns = &job.setup.columns;
    let mut blended = vec![0u16; columns.reach().max(job.stride)];
    band.write_rows(job.row_len, |k, row| {
        let tap = job.setup.rows[first + k];
        simd::exact_vertical(
            job.line(tap.first),
            job.line(tap.second),
            tap.weight,
            &mut blended[..job.stride],
        );
        simd::exact_horizontal(&blended, columns, row)
    })
}

/// Resizes `source` into `out` like `cv::resize(..., INTER_LINEAR_EXACT)`.
pub(crate) fn resize_into<'a>(source: Picture, out: OutBuf<'a>, target: Size) -> &'a mut [u8] {
    // Both orders give the same bytes; without the NEON gather the columns first are the faster one.
    let kernels: [BandKernel; 2] = [columns_first::band, rows_first];
    resize_with(
        kernels[usize::from(cfg!(target_arch = "aarch64"))],
        source,
        out,
        target,
    )
}

/// [`resize_into`] with a chosen order of the two passes.
fn resize_with<'a>(
    kernel: BandKernel,
    source: Picture,
    out: OutBuf<'a>,
    target: Size,
) -> &'a mut [u8] {
    let setup = super::cache::exact(source.channels, source.size, target);
    let job = Job {
        source,
        setup: &setup,
        row_len: target.width * source.channels,
        stride: source.size.width * source.channels,
    };
    for_each_band(out, job.row_len, |first, band| kernel(&job, first, band))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tap(first: usize, second: usize, weight: u16) -> Tap {
        Tap {
            first,
            second,
            weight,
        }
    }

    #[test]
    fn taps_repeat_the_edges_and_weigh_the_fraction() {
        let t = taps(10, 20);
        assert_eq!(t[0], tap(0, 0, 0));
        // Destination 5 sits at source position 2.25.
        assert_eq!(t[5], tap(2, 3, 64));
        assert_eq!(t[19], tap(9, 9, 0));
        assert_eq!(taps(1, 3), [tap(0, 0, 0); 3]);
    }

    #[test]
    fn the_axis_words_are_the_taps_flattened() {
        assert_eq!(exact_axis(10, 20)[15..18], [2, 3, 64]);
        assert_eq!(exact_axis(10, 20).len(), 60);
    }

    /// OpenCV's order: the columns first (kept in 16 bits), then the rows, one rounding at the end.
    fn reference(
        data: &[u8],
        channels: usize,
        (sw, sh): (usize, usize),
        (dw, dh): (usize, usize),
    ) -> Vec<u8> {
        let (cols, rows) = (taps(sw, dw), taps(sh, dh));
        let at = |y: usize, x: usize, c: usize| u32::from(data[(y * sw + x) * channels + c]);
        let mut out = vec![];
        for r in &rows {
            for (x, t) in cols.iter().enumerate() {
                let _ = x;
                for c in 0..channels {
                    let h = |y: usize| {
                        at(y, t.first, c) * (256 - u32::from(t.weight))
                            + at(y, t.second, c) * u32::from(t.weight)
                    };
                    let w = u32::from(r.weight);
                    out.push(((h(r.first) * (256 - w) + h(r.second) * w + (1 << 15)) >> 16) as u8);
                }
            }
        }
        out
    }

    #[test]
    fn both_orders_give_the_bytes_of_columns_first() {
        for channels in 1..=4usize {
            for (s, d) in [
                ((9, 7), (5, 11)),
                ((40, 31), (33, 26)),
                ((64, 48), (21, 17)),
                ((5, 5), (50, 40)),
                ((1, 6), (3, 2)),
                ((100, 40), (9, 5)),
            ] {
                let data = crate::testing::noise((s.0 * channels) as u32, s.1 as u32, 9).into_raw();
                let picture = Picture {
                    data: &data,
                    size: Size {
                        width: s.0,
                        height: s.1,
                    },
                    channels,
                };
                let target = Size {
                    width: d.0,
                    height: d.1,
                };
                let want = reference(&data, channels, s, d);
                let orders: [BandKernel; 2] = [rows_first, super::columns_first::band];
                for kernel in orders {
                    let got = simd::filled(d.0 * d.1 * channels, |buf| {
                        resize_with(kernel, picture, buf, target)
                    });
                    assert_eq!(got, want, "{channels} channels {s:?} -> {d:?}");
                }
            }
        }
    }

    /// Source and target widths of the blend tests: narrow, wide, shrinking by more than a window and growing.
    const WIDTHS: [(usize, usize); 6] =
        [(1, 1), (10, 4), (34, 30), (98, 301), (641, 534), (1000, 90)];

    #[test]
    fn the_vector_blends_match_the_scalar_ones() {
        for channels in 1..=4usize {
            for (width, target) in WIDTHS {
                let columns = Columns::new(&taps(width, target), channels);
                let n = width * channels;
                let (top, bottom) = (
                    crate::testing::noise(n as u32, 1, 3).into_raw(),
                    crate::testing::noise(n as u32, 1, 4).into_raw(),
                );
                for weight in [0u16, 1, 100, 255, 256] {
                    let len = columns.reach().max(n);
                    let (mut fast, mut slow) = (vec![0u16; len], vec![0u16; len]);
                    simd::exact_vertical(&top, &bottom, weight, &mut fast[..n]);
                    vertical_scalar(&top, &bottom, weight, &mut slow[..n]);
                    assert_eq!(
                        fast, slow,
                        "{channels} channels vertical {width} weight {weight}"
                    );
                    let len = target * channels;
                    let got = simd::filled(len, |buf| simd::exact_horizontal(&fast, &columns, buf));
                    let want = simd::filled(len, |buf| horizontal_scalar(&slow, &columns, 0, buf));
                    assert_eq!(got, want, "{channels} channels {width} -> {target}");
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn a_short_blended_row_is_refused() {
        let columns = Columns::new(&taps(8, 8), 1);
        let _ = simd::filled(8, |buf| simd::exact_horizontal(&[0; 7], &columns, buf));
    }
}
