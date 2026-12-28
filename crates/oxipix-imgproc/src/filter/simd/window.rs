//! The rows of a small blur window. On x86_64 the same safe loops are compiled for AVX2 too and chosen at run time.

use crate::filter::blur::Window;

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
