//! ORB (oriented FAST and rotated BRIEF) with the keypoints and descriptors of `cv::ORB`.
//!
//! The output equals OpenCV 5.1.0 bit for bit, in OpenCV's order, on the platforms it is checked on: macOS on
//! Apple silicon, and Linux with glibc on x86_64 and arm64, each against OpenCV built there. It is not the same
//! between those platforms: OpenCV itself differs, because the order of equally strong keypoints comes from the
//! C++ standard library, and the rounding from the compiler and the processor. Other targets follow the closest
//! of the three and are not checked.
//!
//! `WTA_K` 3 and 4 are not implemented. The sampling table comes from OpenCV; see the crate's `NOTICE`.

mod angle;
mod describe;
mod harris;
mod level;
pub(super) mod math;
mod pattern;
mod random;
mod retain;
mod sampling;
#[doc(hidden)]
pub mod stages;
use sampling::{simd, smooth, turn};
mod types;

#[doc(hidden)]
pub use smooth::blur_with;
pub use types::{KeyPoint, OrbError, OrbParams, OrbScore, descriptor_bytes};

use super::features::{Corner, Descriptor, fast};
use image::GrayImage;
use level::Pyramid;

/// `cv::ORB::detect`: oriented keypoints over a scale pyramid, the strongest `n_features` of them.
///
/// # Errors
///
/// [`OrbError`] for parameters `cv::ORB::create` refuses, and for the unsupported `wta_k`.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix_imgproc::orb::{OrbParams, orb_detect};
///
/// let board = GrayImage::from_fn(200, 200, |x, y| Luma([if (x / 24 + y / 24) % 2 == 0 { 0 } else { 255 }]));
/// let keypoints = orb_detect(&board, &OrbParams::default())?;
/// assert!(!keypoints.is_empty());
/// # Ok::<(), oxipix_imgproc::orb::OrbError>(())
/// ```
pub fn orb_detect(image: &GrayImage, params: &OrbParams) -> Result<Vec<KeyPoint>, OrbError> {
    params.validate()?;
    let pyramid = Pyramid::new(image, None, params, params.n_levels);
    Ok(detect(&pyramid, params))
}

/// `cv::ORB::detectAndCompute` without a mask: the keypoints of [`orb_detect`] and their descriptors.
///
/// # Errors
///
/// As [`orb_detect`].
pub fn orb_detect_and_compute(
    image: &GrayImage,
    params: &OrbParams,
) -> Result<(Vec<KeyPoint>, Vec<Descriptor>), OrbError> {
    orb_detect_and_compute_masked(image, None, params)
}

/// [`orb_detect_and_compute`] that only detects where `mask` is non-zero.
///
/// # Errors
///
/// As [`orb_detect`], and [`OrbError::MaskSize`] when the mask and the picture differ in size.
pub fn orb_detect_and_compute_masked(
    image: &GrayImage,
    mask: Option<&GrayImage>,
    params: &OrbParams,
) -> Result<(Vec<KeyPoint>, Vec<Descriptor>), OrbError> {
    params.validate()?;
    if mask.is_some_and(|m| m.dimensions() != image.dimensions()) {
        return Err(OrbError::MaskSize);
    }
    let pyramid = Pyramid::new(image, mask, params, params.n_levels);
    let keypoints = detect(&pyramid, params);
    let descriptors = describe::describe(&pyramid, &keypoints, params);
    Ok((keypoints, descriptors))
}

/// `cv::ORB::compute`: the descriptors of `keypoints`, using their `angle` and `octave`.
///
/// Like OpenCV, it first removes the keypoints within `edge_threshold` of the border of the picture and groups
/// the others by octave, so `keypoints` afterwards matches the returned descriptors one to one.
///
/// # Errors
///
/// As [`orb_detect`], and [`OrbError::InvalidOctave`] for an octave of 64 or more.
pub fn orb_compute(
    image: &GrayImage,
    keypoints: &mut Vec<KeyPoint>,
    params: &OrbParams,
) -> Result<Vec<Descriptor>, OrbError> {
    params.validate()?;
    if let Some(k) = keypoints.iter().find(|k| k.octave >= 64) {
        return Err(OrbError::InvalidOctave(k.octave));
    }
    let levels = keypoints.iter().map(|k| k.octave).max().unwrap_or(0) + 1;
    retain::inside_picture(keypoints, image.dimensions(), params.edge_threshold);
    keypoints.sort_by_key(|k| k.octave);
    let pyramid = Pyramid::new(image, None, params, levels);
    Ok(describe::describe(&pyramid, keypoints, params))
}

/// The keypoints of every level, ranked, oriented and in the coordinates of the input picture.
fn detect(pyramid: &Pyramid<'_>, params: &OrbParams) -> Vec<KeyPoint> {
    let budgets = level::budgets(params);
    let patch = angle::Patch::new(params.patch_size);
    pyramid
        .levels
        .iter()
        .zip(budgets)
        .enumerate()
        .flat_map(|(octave, (level, budget))| {
            let corners = fast(&level.image, params.fast_threshold, true)
                .into_iter()
                .filter(|c| level.allows(c.x, c.y));
            let ranking = Ranking {
                octave: octave as u32,
                scale: level.scale,
                size: level.image.dimensions(),
                budget,
                params,
            };
            ranking.run(
                corners,
                |k| harris::response(level, k),
                |k| patch.angle(level, k),
            )
        })
        .collect()
}

/// How the corners of one level become its keypoints, wherever they and their sums were computed.
struct Ranking<'a> {
    octave: u32,
    scale: f32,
    size: (u32, u32),
    budget: usize,
    params: &'a OrbParams,
}

impl Ranking<'_> {
    /// Keeps the corners away from the border, the strongest first ones by their FAST score and then by
    /// `response`, orients them by `angle` and puts them in the coordinates of the input.
    fn run(
        &self,
        corners: impl Iterator<Item = Corner>,
        response: impl Fn(&KeyPoint) -> f32,
        angle: impl Fn(&KeyPoint) -> f32,
    ) -> Vec<KeyPoint> {
        let size = self.params.patch_size as f32 * self.scale;
        let mut found: Vec<KeyPoint> = corners
            .map(|c| KeyPoint {
                x: c.x as f32,
                y: c.y as f32,
                size,
                angle: -1.0,
                response: c.score as f32,
                octave: self.octave,
            })
            .collect();
        retain::inside_level(&mut found, self.size, self.params.edge_threshold);
        let harris = self.params.score == OrbScore::Harris;
        let first_keep = self.budget.saturating_mul(if harris { 2 } else { 1 });
        retain::best(&mut found, first_keep);
        if harris {
            found.iter_mut().for_each(|k| k.response = response(k));
            retain::best(&mut found, self.budget);
        }
        for k in &mut found {
            k.angle = angle(k);
            k.x *= self.scale;
            k.y *= self.scale;
        }
        found
    }
}
