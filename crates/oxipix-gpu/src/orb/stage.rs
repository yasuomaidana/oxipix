//! The pipelines and the settings of the descriptor's blur.

use oxipix_imgproc::orb::stages::{blur_is_fused, blur_taps};

use crate::context::compile;
use crate::shaders::{ORB_BRIEF_WGSL, ORB_CORNERS_WGSL, ORB_SCORE_WGSL};

/// The compute pipelines of ORB.
pub(crate) struct Pipelines {
    pub(super) score: wgpu::ComputePipeline,
    pub(super) corners: wgpu::ComputePipeline,
    pub(super) brief: wgpu::ComputePipeline,
}

impl Pipelines {
    pub(super) fn new(device: &wgpu::Device) -> Self {
        Self {
            score: compile(device, "oxipix orb score", ORB_SCORE_WGSL),
            corners: compile(device, "oxipix orb corners", ORB_CORNERS_WGSL),
            brief: compile(device, "oxipix orb brief", ORB_BRIEF_WGSL),
        }
    }
}

/// How the shader rounds the blur.
#[derive(Clone, Copy)]
pub(super) struct Blur {
    pub(super) fused: bool,
    /// Every sample in exact integers, not only those near a half. For the tests.
    pub(super) always_exact: bool,
}

impl Blur {
    /// The rounding of this platform's OpenCV.
    pub(super) fn of_platform() -> Self {
        Self {
            fused: blur_is_fused(),
            always_exact: false,
        }
    }

    /// The uniform of the BRIEF shader for a level.
    pub(super) fn uniform(self, (width, height): (u32, u32)) -> [u32; 8] {
        let t = blur_taps();
        [
            width,
            height,
            u32::from(self.fused),
            u32::from(self.always_exact),
            t[0],
            t[1],
            t[2],
            t[3],
        ]
    }
}
