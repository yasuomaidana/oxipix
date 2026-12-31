//! ORB on a resident grey image: [`detect_and_compute`] gives the keypoints and descriptors of
//! `oxipix_imgproc::orb`, and so of `cv::ORB`, without reading a pixel back.
//!
//! The GPU builds the pyramid, finds the FAST corners with their integer sums, and samples the descriptors. The
//! CPU ranks and orients the corners, which is floating point work on the few thousand of them. Two small
//! readbacks: the corners, then the descriptors. The picture is uploaded once, so ORB can end a
//! [`GpuChain`](crate::GpuChain).

mod detect;
mod stage;

#[cfg(test)]
mod tests;

pub(crate) use stage::Pipelines;

use image::GrayImage;
use oxipix_imgproc::features::Descriptor;
use oxipix_imgproc::orb::stages::{self, Plan};
use oxipix_imgproc::orb::{KeyPoint, OrbError, OrbParams};

use crate::{GpuChannels, GpuContext, GpuError, GpuImage};

/// The largest patch whose turned pattern fits the 16-bit offsets the shader reads.
const MAX_PATCH: u32 = 32_000;

/// Why [`detect_and_compute`] failed.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum OrbGpuError {
    /// The parameters or the mask are refused, as by the CPU detector.
    #[error(transparent)]
    Params(#[from] OrbError),
    /// The device could not do the work.
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// `cv::ORB::detectAndCompute` on a [`GpuChannels::Gray`] image, blocking the thread. Not available on
/// `wasm32`: use [`detect_and_compute_async`] there.
///
/// # Errors
///
/// - [`OrbGpuError::Params`] for parameters the CPU detector refuses, a mask of another size, and patches of
///   more than 32 000 pixels;
/// - [`OrbGpuError::Gpu`] for an image of another context or with another layout, a picture too large for the
///   device, and failures of the device.
///
/// # Examples
///
/// ```
/// use oxipix_gpu::{GpuContext, orb};
/// use oxipix_imgproc::orb::OrbParams;
///
/// # fn main() -> Result<(), orb::OrbGpuError> {
/// let Some(ctx) = GpuContext::global() else { return Ok(()) };
/// let picture = ctx.upload(&image::GrayImage::new(128, 96))?;
/// let (keypoints, descriptors) = orb::detect_and_compute(ctx, &picture, None, &OrbParams::default())?;
/// assert_eq!(keypoints.len(), descriptors.len());
/// # Ok(())
/// # }
/// ```
#[cfg(not(target_arch = "wasm32"))]
pub fn detect_and_compute(
    ctx: &GpuContext,
    image: &GpuImage,
    mask: Option<&GrayImage>,
    params: &OrbParams,
) -> Result<(Vec<KeyPoint>, Vec<Descriptor>), OrbGpuError> {
    pollster::block_on(detect_and_compute_async(ctx, image, mask, params))
}

/// [`detect_and_compute`] without blocking the browser.
///
/// # Errors
///
/// As [`detect_and_compute`].
pub async fn detect_and_compute_async(
    ctx: &GpuContext,
    image: &GpuImage,
    mask: Option<&GrayImage>,
    params: &OrbParams,
) -> Result<(Vec<KeyPoint>, Vec<Descriptor>), OrbGpuError> {
    check(ctx, image, mask, params)?;
    if image.width() == 0 || image.height() == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let plan = Plan::new((image.width(), image.height()), params);
    let run = detect::Run::new(ctx, image, &plan, params)?;
    let candidates = run.candidates().await?;
    let keypoints = stages::keypoints(&plan, candidates, mask, params);
    let blur = stage::Blur::of_platform();
    let descriptors = run.describe(&keypoints, blur).await?;
    Ok((keypoints, descriptors))
}

fn check(
    ctx: &GpuContext,
    image: &GpuImage,
    mask: Option<&GrayImage>,
    params: &OrbParams,
) -> Result<(), OrbGpuError> {
    params.validate()?;
    if params.patch_size > MAX_PATCH {
        return Err(OrbError::InvalidPatchSize(params.patch_size).into());
    }
    if !std::sync::Arc::ptr_eq(&ctx.gpu, image.gpu()) {
        return Err(GpuError::ForeignImage.into());
    }
    if image.channels() != GpuChannels::Gray {
        return Err(GpuError::UnsupportedChannels(image.channels()).into());
    }
    if mask.is_some_and(|m| m.dimensions() != (image.width(), image.height())) {
        return Err(OrbError::MaskSize.into());
    }
    Ok(())
}
