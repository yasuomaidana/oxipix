//! Kernels that are a small integer pattern times one scale, summed in 16-bit integers.
//!
//! A kernel such as the `1 / 25` box or a binomial Gaussian has weights `m[j] * q` with small integers `m[j]`.
//! The tap sum `S = sum(m[j] * pixel[j])` then fits 16 bits, so a row of sums vectorises eight or sixteen lanes
//! at a time, and the byte is `round(q * S)`. [`IntegerKernel::new`] only accepts a kernel when that byte provably equals
//! the byte of the `f32` reference (`sum(weight * pixel)` in tap order, rounded half away from zero): it checks
//! every possible non-negative `S` (every negative one is the byte 0) and requires `q * S` to stay farther from a rounding tie than the worst error of the
//! `f32` sum and of the quantisation. A kernel that fails the check takes the general `f32` path.
//!
//! Weights may be negative (a sharpen or a derivative kernel). The sums are then two's complement in the same
//! 16-bit cells, so they must fit `i16`, and a negative sum is the byte 0.

use crate::bands::{OutBuf, filled, for_each_band};
use crate::rows::{clamp_row, pad_row};

/// Output bytes from which the bands run on several threads.
const THREADS_FROM: usize = 1 << 18;

/// Taps of the direct form that share one pass over the accumulators.
const GROUP: usize = 5;

/// Rows that are handed out together, so that the rows two bands compute twice stay a small share.
const BAND_ROWS: usize = 16;

/// The integer form of a kernel and the exact fixed-point conversion of its sums.
#[derive(Debug, Clone)]
pub struct IntegerKernel {
    side: usize,
    /// Row-major integer weights.
    weights: Vec<i16>,
    /// `(down, across)` when `weights[i * side + j] == down[i] * across[j]`.
    separable: Option<(Vec<i16>, Vec<i16>)>,
    /// Whether a weight is negative, so that the sums are read as `i16`.
    signed: bool,
    multiplier: u32,
    shift: u32,
}

fn gcd(a: u32, b: u32) -> u32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

impl IntegerKernel {
    /// The integer form of `kernel` (`side` odd, `side * side` weights), or `None` when the byte equality of
    /// the integer sums with the `f32` reference is not proven: a tie of the rounding, a side other than 3, 5
    /// or 7, or sums that do not fit 16 bits (`i16` when a weight is negative).
    #[must_use]
    pub fn new(kernel: &[f32], side: usize) -> Option<Self> {
        if !(3..=7).contains(&side) || kernel.iter().any(|w| !w.is_finite()) {
            return None;
        }
        let (weights, unit, off) = Self::quantise(kernel)?;
        let (largest, smallest) = Self::range(&weights);
        let signed = smallest > 0;
        let limit = if signed {
            i16::MAX as u32
        } else {
            u32::from(u16::MAX)
        };
        if largest.max(smallest) > limit {
            return None;
        }
        // Worst gap between the reference and `unit * S`: the weights' own rounding to the pattern, the
        // `taps + 1` roundings (each at most half an `f32` epsilon of the largest partial sum, doubled for the
        // products) of the `f32` sum, and this path's own arithmetic.
        let spread: f64 = kernel.iter().map(|w| f64::from(w.abs())).sum::<f64>() * 255.0;
        let epsilon = f64::from(f32::EPSILON);
        let margin = off * 255.0
            + (kernel.len() + 1) as f64 * spread * epsilon
            + 1e-4
            + unit * f64::from(largest + smallest) * 2.0 * epsilon;
        let (multiplier, shift) = Self::scale(unit, largest)?;
        let plan = Self {
            side,
            separable: Self::split(&weights, side),
            weights,
            signed,
            multiplier,
            shift,
        };
        plan.proves(unit, largest, margin).then_some(plan)
    }

    /// The integer weights `m` with `weight ~ m * unit` (`unit` is the smallest magnitude), and the total
    /// distance of the weights from that pattern; `None` when a weight is more than 255 units or all are zero.
    fn quantise(kernel: &[f32]) -> Option<(Vec<i16>, f64, f64)> {
        let unit = kernel
            .iter()
            .map(|w| w.abs())
            .filter(|w| *w > 0.0)
            .reduce(f32::min)?;
        let unit = f64::from(unit);
        let multiples: Vec<f64> = kernel
            .iter()
            .map(|w| (f64::from(*w) / unit).round())
            .collect();
        let off = kernel
            .iter()
            .zip(&multiples)
            .map(|(w, m)| (f64::from(*w) - m * unit).abs())
            .sum();
        let fits = multiples.iter().all(|m| m.abs() <= 255.0);
        fits.then(|| (multiples.iter().map(|m| *m as i16).collect(), unit, off))
    }

    /// The largest tap sum and the magnitude of the smallest one.
    fn range(weights: &[i16]) -> (u32, u32) {
        let total = |sign: i16| {
            weights
                .iter()
                .map(|m| u32::from((m * sign).max(0).unsigned_abs()))
                .sum::<u32>()
                * 255
        };
        (total(1), total(-1))
    }

    /// Whether, for every possible non-negative tap sum, the fixed-point byte is the rounded `unit * sum` and that value
    /// stays farther than `margin` from a rounding tie (where the `f32` reference could go either way).
    fn proves(&self, unit: f64, largest: u32, margin: f64) -> bool {
        (0..=largest).all(|sum| {
            let exact = unit * f64::from(sum);
            let tie = exact < 255.0 && (exact.fract() - 0.5).abs() <= margin;
            let want = if exact >= 255.0 {
                255
            } else {
                (exact + 0.5).floor() as u32
            };
            !tie && self.convert(sum as u16) == want
        })
    }

    /// `(multiplier, shift)` with `(S * multiplier + 2^(shift - 1)) >> shift == round(unit * S)` in 32 bits.
    fn scale(unit: f64, largest: u32) -> Option<(u32, u32)> {
        (8..=30u32).rev().find_map(|shift| {
            let multiplier = (unit * f64::from(1u32 << shift)).round();
            let fits = multiplier >= 1.0
                && f64::from(largest) * multiplier + f64::from(1u32 << (shift - 1))
                    < f64::from(u32::MAX);
            fits.then_some((multiplier as u32, shift))
        })
    }

    /// The `(down, across)` factors of an integer matrix of rank one.
    fn split(weights: &[i16], side: usize) -> Option<(Vec<i16>, Vec<i16>)> {
        let first = weights
            .chunks_exact(side)
            .find(|row| row.iter().any(|m| *m != 0))
            .expect("the smallest weight is one unit");
        let g = first
            .iter()
            .fold(0, |g, m| gcd(g, u32::from(m.unsigned_abs())));
        let across: Vec<i16> = first.iter().map(|m| m / g as i16).collect();
        let pivot = (across.iter().position(|m| *m != 0)).expect("a row with a weight");
        let down = weights
            .chunks_exact(side)
            .map(|row| {
                let a = row[pivot] / across[pivot];
                row.iter()
                    .zip(&across)
                    .all(|(m, b)| i32::from(*m) == i32::from(a) * i32::from(*b))
                    .then_some(a)
            })
            .collect::<Option<Vec<i16>>>()?;
        Some((down, across))
    }

    /// Side of the window.
    #[must_use]
    pub fn side(&self) -> usize {
        self.side
    }

    /// The integer weights `m`, row-major; with `S = max(0, sum(m * pixel))` the byte is
    /// `min(255, (S * multiplier + half) >> shift)` and `half = 1 << (shift - 1)`, in 32-bit unsigned arithmetic.
    #[must_use]
    pub fn weights(&self) -> &[i16] {
        &self.weights
    }

    /// The multiplier of the fixed-point conversion of a tap sum.
    #[must_use]
    pub fn multiplier(&self) -> u32 {
        self.multiplier
    }

    /// The shift of the fixed-point conversion of a tap sum.
    #[must_use]
    pub fn shift(&self) -> u32 {
        self.shift
    }

    /// The output byte of a non-negative tap sum.
    #[inline(always)]
    fn convert(&self, sum: u16) -> u32 {
        ((u32::from(sum) * self.multiplier + (1 << (self.shift - 1))) >> self.shift).min(255)
    }

    /// Writes the bytes of a row of tap sums. A unit of exactly one (integer weights) needs no multiply.
    #[inline(always)]
    fn emit<'a>(&self, sums: &[u16], dst: OutBuf<'a>) -> &'a mut [u8] {
        let unit = self.multiplier == 1 << self.shift;
        match (self.signed, unit) {
            (true, true) => dst.zip_from(sums, sums, |s, _| (s as i16).clamp(0, 255) as u8),
            (true, false) => dst.zip_from(sums, sums, |s, _| {
                self.convert((s as i16).max(0) as u16) as u8
            }),
            (false, true) => dst.zip_from(sums, sums, |s, _| s.min(255) as u8),
            (false, false) => dst.zip_from(sums, sums, |s, _| self.convert(s) as u8),
        }
    }

    /// The row-major bytes of `raw` (`channels` interleaved, `row_len` bytes a row, a whole number of rows)
    /// filtered by this kernel; equal to the `f32` [`filter2d`](super::filter2d) on every byte.
    #[must_use]
    pub fn apply(&self, raw: &[u8], row_len: usize, channels: usize) -> Vec<u8> {
        filled(raw.len(), |out| match self.side {
            3 => self.bands::<3>(raw, row_len, channels, out),
            5 => self.bands::<5>(raw, row_len, channels, out),
            _ => self.bands::<7>(raw, row_len, channels, out),
        })
    }

    fn bands<'a, const N: usize>(
        &self,
        raw: &[u8],
        row_len: usize,
        channels: usize,
        out: OutBuf<'a>,
    ) -> &'a mut [u8] {
        let height = raw.len() / row_len;
        for_each_band(THREADS_FROM, out, row_len * BAND_ROWS, |unit, band| {
            let first = unit * BAND_ROWS;
            match &self.separable {
                Some((down, across)) => self.separable_band::<N>(
                    raw,
                    (row_len, channels, height),
                    first,
                    (down, across),
                    band,
                ),
                None => self.direct_band::<N>(raw, (row_len, channels, height), first, band),
            }
        })
    }

    /// Rows of a band for a separable pattern: the horizontal sums of the rows the band needs sit in a ring, and
    /// each output row adds `N` of them.
    fn separable_band<'a, const N: usize>(
        &self,
        raw: &[u8],
        (row_len, channels, height): (usize, usize, usize),
        first: usize,
        (down, across): (&[i16], &[i16]),
        band: OutBuf<'a>,
    ) -> &'a mut [u8] {
        let across: [u16; N] = std::array::from_fn(|t| across[t] as u16);
        let down: [u16; N] = std::array::from_fn(|t| down[t] as u16);
        let mut ring = vec![0u16; N * row_len];
        let (mut padded, mut acc) = (Vec::new(), vec![0u16; row_len]);
        let mut next = first.saturating_sub(N / 2);
        band.write_rows(row_len, |k, dst| {
            let y = first + k;
            while next <= (y + N / 2).min(height - 1) {
                pad_row(
                    &raw[next * row_len..][..row_len],
                    channels,
                    N / 2,
                    &mut padded,
                );
                let slot = &mut ring[(next % N) * row_len..][..row_len];
                let taps: [&[u8]; N] = std::array::from_fn(|t| &padded[t * channels..][..row_len]);
                for (i, o) in slot.iter_mut().enumerate() {
                    let mut sum = 0u16;
                    for t in 0..N {
                        sum = sum.wrapping_add(across[t].wrapping_mul(u16::from(taps[t][i])));
                    }
                    *o = sum;
                }
                next += 1;
            }
            let rows: [&[u16]; N] = std::array::from_fn(|t| {
                let row = clamp_row(y, t as isize - (N / 2) as isize, height);
                &ring[(row % N) * row_len..][..row_len]
            });
            for (i, a) in acc.iter_mut().enumerate() {
                let mut sum = 0u16;
                for t in 0..N {
                    sum = sum.wrapping_add(down[t].wrapping_mul(rows[t][i]));
                }
                *a = sum;
            }
            self.emit(&acc, dst)
        })
    }

    /// Rows of a band for any pattern: every output row adds the `N * N` shifted rows of its window.
    fn direct_band<'a, const N: usize>(
        &self,
        raw: &[u8],
        (row_len, channels, height): (usize, usize, usize),
        first: usize,
        band: OutBuf<'a>,
    ) -> &'a mut [u8] {
        let stride = row_len + (N - 1) * channels;
        let mut ring = vec![0u8; N * stride];
        let (mut padded, mut acc) = (Vec::new(), vec![0u16; row_len]);
        let mut next = first.saturating_sub(N / 2);
        band.write_rows(row_len, |k, dst| {
            let y = first + k;
            while next <= (y + N / 2).min(height - 1) {
                pad_row(
                    &raw[next * row_len..][..row_len],
                    channels,
                    N / 2,
                    &mut padded,
                );
                ring[(next % N) * stride..][..stride].copy_from_slice(&padded);
                next += 1;
            }
            // The shifted row under each tap that is not zero.
            let mut taps = [(&ring[..0], 0u16); 49];
            let mut used = 0;
            for (j, weight) in self.weights.iter().enumerate() {
                if *weight == 0 {
                    continue;
                }
                let row = clamp_row(y, (j / N) as isize - (N / 2) as isize, height);
                let line = &ring[(row % N) * stride + (j % N) * channels..][..row_len];
                taps[used] = (line, *weight as u16);
                used += 1;
            }
            acc.fill(0);
            let (groups, rest) = taps[..used].as_chunks::<GROUP>();
            for group in groups {
                add_taps(&mut acc, group);
            }
            for &tap in rest {
                add_taps(&mut acc, &[tap]);
            }
            self.emit(&acc, dst)
        })
    }
}

/// `acc[i] += sum(weight * line[i])` over the `K` taps, in one pass, wrapping.
#[inline(always)]
fn add_taps<const K: usize>(acc: &mut [u16], taps: &[(&[u8], u16); K]) {
    let lines: [&[u8]; K] = std::array::from_fn(|t| &taps[t].0[..acc.len()]);
    for (i, a) in acc.iter_mut().enumerate() {
        let mut sum = *a;
        for t in 0..K {
            sum = sum.wrapping_add(taps[t].1.wrapping_mul(u16::from(lines[t][i])));
        }
        *a = sum;
    }
}
