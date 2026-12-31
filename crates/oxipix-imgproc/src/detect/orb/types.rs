//! The parameters, results and errors of ORB.

use super::super::features::Descriptor;
use std::fmt;

/// What ranks the keypoints of a level (`cv::ORB::ScoreType`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum OrbScore {
    /// The Harris corner response over 7x7 pixels, OpenCV's default.
    Harris,
    /// The FAST score.
    Fast,
}

/// The parameters of `cv::ORB::create`; [`Default`] gives OpenCV's defaults.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrbParams {
    /// Keypoints to keep over all levels (500). Ties on the weakest kept response are all kept.
    pub n_features: usize,
    /// Size ratio of one level to the next (1.2), above 1.
    pub scale_factor: f32,
    /// Levels of the pyramid (8).
    pub n_levels: u32,
    /// Distance from the border of a level within which nothing is detected (31).
    pub edge_threshold: u32,
    /// Level that holds the input picture (0); the levels below it are enlargements.
    pub first_level: u32,
    /// Points compared for each descriptor element; only 2 is implemented.
    pub wta_k: u8,
    /// How keypoints are ranked (Harris).
    pub score: OrbScore,
    /// Side of the oriented patch (31). Other sizes sample a fixed random pattern, as OpenCV does.
    pub patch_size: u32,
    /// Threshold of the FAST detector (20).
    pub fast_threshold: u8,
}

impl Default for OrbParams {
    fn default() -> Self {
        Self {
            n_features: 500,
            scale_factor: 1.2,
            n_levels: 8,
            edge_threshold: 31,
            first_level: 0,
            wta_k: 2,
            score: OrbScore::Harris,
            patch_size: 31,
            fast_threshold: 20,
        }
    }
}

/// Largest `n_levels` and `first_level`, and largest `patch_size` and `edge_threshold`: far beyond any picture
/// that has keypoints, and small enough for the arithmetic.
const MAX_LEVELS: u32 = 64;
const MAX_PIXELS: u32 = 1 << 14;

impl OrbParams {
    /// The checks of `cv::ORB::create`, and the limits of this implementation.
    ///
    /// # Errors
    ///
    /// The first parameter that is not accepted.
    pub fn validate(&self) -> Result<(), OrbError> {
        let checks = [
            (self.wta_k == 2, OrbError::UnsupportedWtaK(self.wta_k)),
            (
                self.scale_factor.is_finite() && self.scale_factor > 1.0,
                OrbError::InvalidScaleFactor,
            ),
            (
                (1..=MAX_LEVELS).contains(&self.n_levels) && self.first_level <= MAX_LEVELS,
                OrbError::InvalidLevels,
            ),
            (
                (2..=MAX_PIXELS).contains(&self.patch_size),
                OrbError::InvalidPatchSize(self.patch_size),
            ),
            (
                self.edge_threshold <= MAX_PIXELS,
                OrbError::InvalidEdgeThreshold(self.edge_threshold),
            ),
        ];
        checks
            .into_iter()
            .find(|(accepted, _)| !accepted)
            .map_or(Ok(()), |(_, error)| Err(error))
    }
}

/// A keypoint, as `cv::KeyPoint`, in the coordinates of the input picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KeyPoint {
    /// Column.
    pub x: f32,
    /// Row.
    pub y: f32,
    /// Side of the patch it describes: `patch_size` times the scale of its level.
    pub size: f32,
    /// Orientation in degrees, `0..=360`.
    pub angle: f32,
    /// Harris response or FAST score.
    pub response: f32,
    /// Level of the pyramid it was found on.
    pub octave: u32,
}

/// Why ORB refused to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum OrbError {
    /// Only `wta_k == 2` is implemented.
    UnsupportedWtaK(u8),
    /// `scale_factor` must be finite and above 1.
    InvalidScaleFactor,
    /// `n_levels` must be between 1 and 64, and `first_level` at most 64.
    InvalidLevels,
    /// `patch_size` must be between 2 and 16384.
    InvalidPatchSize(u32),
    /// `edge_threshold` must be at most 16384.
    InvalidEdgeThreshold(u32),
    /// The mask and the picture differ in size.
    MaskSize,
    /// A keypoint names a level beyond the 64th.
    InvalidOctave(u32),
}

impl fmt::Display for OrbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedWtaK(k) => write!(f, "wta_k {k} is not implemented, only 2"),
            Self::InvalidScaleFactor => f.write_str("scale_factor must be above 1"),
            Self::InvalidLevels => f.write_str("n_levels must be 1 to 64, first_level at most 64"),
            Self::InvalidPatchSize(s) => write!(f, "patch_size {s} is outside 2 to 16384"),
            Self::InvalidEdgeThreshold(t) => write!(f, "edge_threshold {t} is above 16384"),
            Self::MaskSize => f.write_str("the mask and the picture differ in size"),
            Self::InvalidOctave(o) => write!(f, "keypoint octave {o} is out of range"),
        }
    }
}

impl std::error::Error for OrbError {}

/// A descriptor as the 32 bytes of the OpenCV `Mat` row: bit `i` is bit `i % 8` of byte `i / 8`.
#[must_use]
pub fn descriptor_bytes(descriptor: &Descriptor) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (chunk, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(descriptor) {
        *chunk = word.to_le_bytes();
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    fn with(change: impl FnOnce(&mut OrbParams)) -> OrbParams {
        let mut params = OrbParams::default();
        change(&mut params);
        params
    }

    #[rstest]
    #[case(with(|p| p.wta_k = 3), OrbError::UnsupportedWtaK(3))]
    #[case(with(|p| p.scale_factor = 1.0), OrbError::InvalidScaleFactor)]
    #[case(with(|p| p.scale_factor = f32::NAN), OrbError::InvalidScaleFactor)]
    #[case(with(|p| p.n_levels = 0), OrbError::InvalidLevels)]
    #[case(with(|p| p.n_levels = 65), OrbError::InvalidLevels)]
    #[case(with(|p| p.first_level = 65), OrbError::InvalidLevels)]
    #[case(with(|p| p.patch_size = 1), OrbError::InvalidPatchSize(1))]
    #[case(with(|p| p.edge_threshold = 20_000), OrbError::InvalidEdgeThreshold(20_000))]
    fn bad_parameters_are_named(#[case] params: OrbParams, #[case] want: OrbError) {
        assert_eq!(params.validate(), Err(want));
        assert!(!want.to_string().is_empty());
    }

    #[rstest]
    #[case(OrbError::MaskSize)]
    #[case(OrbError::InvalidOctave(70))]
    fn the_errors_of_the_inputs_say_what_they_are(#[case] error: OrbError) {
        assert!(!error.to_string().is_empty());
    }

    #[test]
    fn the_defaults_are_accepted() {
        assert_eq!(OrbParams::default().validate(), Ok(()));
    }

    #[test]
    fn descriptor_bytes_are_little_endian_words() {
        let bytes = descriptor_bytes(&[0x0807_0605_0403_0201, 0, 0, 1 << 63]);
        assert_eq!(bytes[..9], [1, 2, 3, 4, 5, 6, 7, 8, 0]);
        assert_eq!(bytes[31], 0x80);
    }
}
