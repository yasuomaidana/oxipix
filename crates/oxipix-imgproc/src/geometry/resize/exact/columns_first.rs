//! The order of the exact kernel where no table gather speeds up the columns: each source row is resampled once,
//! the last two are kept, and the output rows blend them in a loop the compiler turns into vectors.

use super::super::RowCache;
use super::super::simd::OutBuf;
use super::{Job, Tap};

/// `first * (256 - weight) + second * weight`, which is at most `255 * 256`.
fn blend(first: u16, second: u16, weight: u16) -> u16 {
    first * (256 - weight) + second * weight
}

/// Resamples one source row of `C`-channel pixels to `columns.len()` pixels.
fn resample<const C: usize>(line: &[u8], columns: &[Tap], out: &mut [u16]) {
    for (pixel, tap) in out.as_chunks_mut::<C>().0.iter_mut().zip(columns) {
        let at = |i: usize| &line[i * C..][..C];
        for ((o, &a), &b) in pixel.iter_mut().zip(at(tap.first)).zip(at(tap.second)) {
            *o = blend(u16::from(a), u16::from(b), tap.weight);
        }
    }
}

/// Blends two resampled rows into bytes, rounding once.
fn vertical<'a>(top: &[u16], bottom: &[u16], weight: u16, out: OutBuf<'a>) -> &'a mut [u8] {
    let (top, bottom) = (&top[..out.len()], &bottom[..out.len()]);
    let (w0, w1) = (u32::from(256 - weight), u32::from(weight));
    out.zip_from(top, bottom, |a, b| {
        ((u32::from(a) * w0 + u32::from(b) * w1 + (1 << 15)) >> 16) as u8
    })
}

/// The output rows of `band`, the first of which is row `first` of the picture.
pub(super) fn band<'a>(job: &Job, first: usize, band: OutBuf<'a>) -> &'a mut [u8] {
    let by_channels = [resample::<1>, resample::<2>, resample::<3>, resample::<4>];
    let resample = by_channels[job.source.channels - 1];
    let mut cache = RowCache::<u16>::new(job.row_len);
    band.write_rows(job.row_len, |k, row| {
        let tap = job.setup.rows[first + k];
        let fill = |index: usize, buffer: &mut [u16]| {
            resample(job.line(index), &job.setup.across, buffer);
        };
        let (top, bottom) = cache.pair(tap.first, tap.second, fill);
        vertical(top, bottom, tap.weight, row)
    })
}
