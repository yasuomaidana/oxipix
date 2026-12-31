//! Template matching: the scores and methods of `imageproc::template_matching`.
//!
//! `match_template` and `match_template_with_mask` need the feature `fft` (on by default); [`Method`] and
//! [`Scores`] are always there, because the GPU twin in `oxipix-gpu` uses them without a transform.

#[cfg(feature = "fft")]
mod masked;
#[cfg(feature = "fft")]
mod matching;

use image::{ImageBuffer, Luma};
#[cfg(feature = "fft")]
pub use masked::match_template_with_mask;
#[cfg(feature = "fft")]
pub use matching::match_template;

/// Scores for every position where the template fits inside the picture.
pub type Scores = ImageBuffer<Luma<f32>, Vec<f32>>;

/// How the template is compared with each window; the definitions are those of `imageproc`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Sum of squared differences; lower is better.
    Sse,
    /// [`Method::Sse`] divided by `sqrt(sum I^2 * sum T^2)`; lower is better.
    SseNormalized,
    /// Cross-correlation `sum I T`; higher is better.
    Ccorr,
    /// [`Method::Ccorr`] divided by `sqrt(sum I^2 * sum T^2)`; higher is better.
    CcorrNormalized,
}
