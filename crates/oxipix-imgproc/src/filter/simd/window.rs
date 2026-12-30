//! The rows of a blur window, in the version for the CPU. The small windows are safe loops, compiled on x86_64 for
//! AVX2 too and chosen at run time; the wide ones are the explicit vector code of `taps`.

use crate::bands::OutBuf;
use crate::filter::blur::{Wide, Window};

/// [`Window::rows`], in the version for this CPU.
#[cfg(not(target_arch = "x86_64"))]
pub(in crate::filter) fn fill_window_rows<const N: usize, F: Fn(&[u8], &mut [u8])>(
    window: &Window<'_, N, F>,
    first: usize,
    band: &mut [u8],
) {
    window.rows(first, band);
}

/// [`Window::rows`], in the version for this CPU.
#[cfg(target_arch = "x86_64")]
pub(in crate::filter) fn fill_window_rows<'a, const N: usize, F: Fn(&[u8], &mut [u8])>(
    window: &Window<'a, N, F>,
    first: usize,
    band: &mut [u8],
) {
    #[target_feature(enable = "avx2")]
    fn vector<const N: usize, F: Fn(&[u8], &mut [u8])>(
        window: &Window<'_, N, F>,
        first: usize,
        band: &mut [u8],
    ) {
        window.rows(first, band);
    }
    // SAFETY: this version is only chosen when the CPU reports AVX2, the one feature it needs.
    let vector: fn(&Window<'a, N, F>, usize, &mut [u8]) =
        |window, first, band| unsafe { vector(window, first, band) };
    let avx2 = is_x86_feature_detected!("avx2");
    let run = if avx2 { vector } else { Window::rows };
    run(window, first, band);
}

/// A version of [`Wide::rows`].
#[cfg(any(test, target_arch = "x86_64"))]
type WideRows = for<'b> fn(&Wide<'_>, usize, OutBuf<'b>) -> &'b mut [u8];

#[cfg(target_arch = "aarch64")]
use super::taps::Neon as Native;
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use super::taps::Plain as Native;

/// [`Wide::rows`], in the version for this CPU.
#[cfg(not(target_arch = "x86_64"))]
pub(in crate::filter) fn fill_wide_rows<'b>(
    wide: &Wide<'_>,
    first: usize,
    band: OutBuf<'b>,
) -> &'b mut [u8] {
    // SAFETY: NEON is part of the aarch64 baseline of every Rust target with `std`, and the arrays of the other
    // targets need no instruction set.
    unsafe { wide.rows::<Native>(first, band) }
}

/// [`Wide::rows`] with SSE2, and with AVX2 when the CPU reports it.
#[cfg(target_arch = "x86_64")]
fn wide_rows_on_x86() -> (WideRows, Option<WideRows>) {
    use super::taps::{Avx2, Sse2};
    #[target_feature(enable = "avx2")]
    fn vector<'b>(wide: &Wide<'_>, first: usize, band: OutBuf<'b>) -> &'b mut [u8] {
        // SAFETY: this function is compiled for AVX2 and only handed out, below, for a CPU that has it.
        unsafe { wide.rows::<Avx2>(first, band) }
    }
    // SAFETY: SSE2 is part of the x86-64 baseline.
    let sse2: WideRows = |wide, first, band| unsafe { wide.rows::<Sse2>(first, band) };
    // SAFETY: this version is only handed out when the CPU reports AVX2, the one feature it needs.
    let avx2: WideRows = |wide, first, band| unsafe { vector(wide, first, band) };
    (sse2, is_x86_feature_detected!("avx2").then_some(avx2))
}

/// [`Wide::rows`], in the version for this CPU.
#[cfg(target_arch = "x86_64")]
pub(in crate::filter) fn fill_wide_rows<'b>(
    wide: &Wide<'_>,
    first: usize,
    band: OutBuf<'b>,
) -> &'b mut [u8] {
    let (sse2, avx2) = wide_rows_on_x86();
    avx2.unwrap_or(sse2)(wide, first, band)
}

/// Every version of [`Wide::rows`] that this CPU runs, for the tests to compare them all.
#[cfg(test)]
pub(in crate::filter) fn wide_rows_versions() -> Vec<WideRows> {
    #[cfg(target_arch = "x86_64")]
    let versions = {
        let (sse2, avx2) = wide_rows_on_x86();
        std::iter::once(sse2).chain(avx2).collect()
    };
    #[cfg(not(target_arch = "x86_64"))]
    let versions = vec![fill_wide_rows as WideRows];
    versions
}
