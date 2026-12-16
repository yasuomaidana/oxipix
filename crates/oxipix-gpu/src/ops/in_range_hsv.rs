//! The HSV range test as a chain operation.

use oxipix_imgproc::threshold::{HsvRange, in_range_hsv};

use crate::op::sealed::{Kernel, KernelId, Step};
use crate::{GpuChannels, GpuOp};

/// 255 where the colour of a pixel is inside any of `ranges`, 0 elsewhere. RGBA in (alpha is ignored), grey out.
/// Equal to the CPU on every byte. CPU twin: [`oxipix_imgproc::threshold::in_range_hsv`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InRangeHsv {
    /// The HSV ranges; a pixel inside any one of them is selected, so none selects nothing.
    pub ranges: Vec<HsvRange>,
}

impl Kernel for InRangeHsv {
    fn step(&self, width: u32, height: u32) -> Step {
        let dims = [width, height, self.ranges.len() as u32, 0];
        let mut table: Vec<[u32; 4]> = self
            .ranges
            .iter()
            .map(|r| {
                let span = r.hue_high.wrapping_sub(r.hue_low);
                [r.hue_low, span, r.saturation, r.value].map(u32::from)
            })
            .collect();
        // A binding cannot be empty; the count above keeps the shader from reading this entry.
        if table.is_empty() {
            table.push([0; 4]);
        }
        Step {
            kernel: KernelId::InRangeHsv,
            uniforms: vec![bytemuck::cast_slice(&dims).to_vec()],
            tables: vec![bytemuck::cast_slice(&table).to_vec()],
            grid: (GpuChannels::Gray.words_per_row(width), height),
        }
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let rgb = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .flat_map(|&[r, g, b, _]| [r, g, b])
            .collect();
        let rgb = image::RgbImage::from_raw(width, height, rgb).expect("buffer matches dimensions");
        in_range_hsv(&rgb, &self.ranges).into_raw()
    }
}

impl GpuOp for InRangeHsv {
    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Rgba).then_some(GpuChannels::Gray)
    }
}
