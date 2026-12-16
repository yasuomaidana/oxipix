//! The exact Euclidean distance transform on resident masks, as the two passes of
//! [`oxipix_imgproc::distance::euclidean`]: [`DistanceColumns`] then [`DistanceRows`].
//!
//! The results are `f32` values, one per pixel. A resident image holds them as four bytes a pixel
//! ([`GpuChannels::Rgba`]), least significant first; [`distance_values`] reads them back.

use image::{GrayImage, RgbaImage};
use oxipix_imgproc::distance::{column_distances, row_distances};

use crate::op::sealed::{Kernel, KernelId, Step};
use crate::run::WORKGROUP;
use crate::{GpuChain, GpuChannels, GpuOp};

/// Longest side the shaders accept: up to it a squared distance fits in 32 bits.
const MAX_SIDE: u32 = 46_340;

/// The pass of one invocation per line, for `lines` columns or rows.
fn step(kernel: KernelId, width: u32, height: u32, lines: u32) -> Step {
    let nothing = 1e20f32.sqrt().to_bits();
    let params = [
        width,
        height,
        GpuChannels::Gray.words_per_row(width),
        nothing,
    ];
    Step {
        kernel,
        uniforms: vec![bytemuck::cast_slice(&params).to_vec()],
        tables: Vec::new(),
        grid: (WORKGROUP, lines.div_ceil(WORKGROUP)),
    }
}

/// The size of the input, or an empty one (which the chain rejects) when a side is too long.
fn same_size(width: u32, height: u32) -> (u32, u32) {
    if width.max(height) > MAX_SIDE {
        return (0, 0);
    }
    (width, height)
}

fn floats(bytes: &[u8]) -> Vec<f32> {
    let (words, _) = bytes.as_chunks::<4>();
    words.iter().map(|b| f32::from_le_bytes(*b)).collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The `f32` distances of a picture downloaded after [`DistanceRows`], row-major.
#[must_use]
pub fn distance_values(image: &RgbaImage) -> Vec<f32> {
    floats(image.as_raw())
}

/// First pass of the distance transform of a grey mask: for every pixel, the distance to the nearest zero pixel
/// of its column. Gray to four bytes a pixel.
/// CPU twin: [`oxipix_imgproc::distance::column_distances`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DistanceColumns;

impl Kernel for DistanceColumns {
    fn step(&self, width: u32, height: u32) -> Step {
        step(KernelId::DistanceColumns, width, height, width)
    }

    fn cpu(&self, pixels: &[u8], width: u32, height: u32, _: GpuChannels) -> Vec<u8> {
        let mask =
            GrayImage::from_raw(width, height, pixels.to_vec()).expect("buffer matches dimensions");
        bytes(&column_distances(&mask))
    }
}

impl GpuOp for DistanceColumns {
    fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        same_size(width, height)
    }

    fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
        (input == GpuChannels::Gray).then_some(GpuChannels::Rgba)
    }
}

/// Second pass of the distance transform: the Euclidean distances from the result of [`DistanceColumns`].
/// CPU twin: [`oxipix_imgproc::distance::row_distances`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DistanceRows;

impl Kernel for DistanceRows {
    fn step(&self, width: u32, height: u32) -> Step {
        step(KernelId::DistanceRows, width, height, height)
    }

    fn cpu(&self, pixels: &[u8], width: u32, _: u32, _: GpuChannels) -> Vec<u8> {
        let mut values = floats(pixels);
        values
            .chunks_exact_mut(width as usize)
            .for_each(row_distances);
        bytes(&values)
    }
}

impl GpuOp for DistanceRows {
    fn output_size(&self, width: u32, height: u32) -> (u32, u32) {
        same_size(width, height)
    }
}

impl GpuChain<'_> {
    /// Appends the exact Euclidean distance transform of a grey mask: [`DistanceColumns`] then
    /// [`DistanceRows`]. Equal to [`oxipix_imgproc::distance::euclidean`]; read the result with
    /// [`distance_values`].
    ///
    /// # Examples
    ///
    /// ```
    /// use image::{GrayImage, Luma, Rgba};
    /// use oxipix_gpu::{GpuContext, distance_values};
    ///
    /// # fn main() -> Result<(), oxipix_gpu::GpuError> {
    /// let Some(ctx) = GpuContext::global() else { return Ok(()) };
    /// let mut mask = GrayImage::from_pixel(5, 1, Luma([255]));
    /// mask.put_pixel(0, 0, Luma([0]));
    /// let out = ctx.chain().then_distance_transform().run(&ctx.upload(&mask)?)?;
    /// assert_eq!(distance_values(&out.download::<Rgba<u8>>()?), [0.0, 1.0, 2.0, 3.0, 4.0]);
    /// # Ok(())
    /// # }
    /// ```
    pub fn then_distance_transform(self) -> Self {
        self.then(DistanceColumns).then(DistanceRows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuContext, GpuError};
    use image::{Luma, Rgba};
    use oxipix_imgproc::distance::euclidean;
    use rstest::rstest;

    /// Masks of several shapes: scattered zeros, none, one in a corner (the longest distances) and stripes.
    fn mask(width: u32, height: u32, shape: u32) -> GrayImage {
        GrayImage::from_fn(width, height, |x, y| {
            let zero = match shape {
                0 => (x * 31 + y * 17) % 97 < 9,
                1 => false,
                2 => (x, y) == (0, 0),
                3 => (x, y) == (width - 1, height - 1),
                _ => (x / 9 + y / 5) % 2 == 0,
            };
            Luma([if zero { 0 } else { 200 }])
        })
    }

    fn expected(mask: &GrayImage) -> Vec<u8> {
        bytes(&euclidean(mask))
    }

    #[rstest]
    fn the_cpu_twins_are_the_cpu_transform(
        #[values((1, 1), (5, 40), (33, 1), (70, 45))] size: (u32, u32),
        #[values(0, 1, 2, 3, 4)] shape: u32,
    ) -> Result<(), GpuError> {
        let m = mask(size.0, size.1, shape);
        let (w, h) = size;
        let columns = DistanceColumns.run_cpu(m.as_raw(), w, h, GpuChannels::Gray)?;
        let rows = DistanceRows.run_cpu(&columns, w, h, GpuChannels::Rgba)?;
        assert_eq!(rows, expected(&m));
        Ok(())
    }

    #[rstest]
    fn the_shaders_equal_the_cpu_transform(
        // The last two have distances above 4096, where a squared distance no longer fits in an `f32`.
        #[values((1, 1), (5, 40), (33, 1), (523, 600), (9000, 3), (3, 9000))] size: (u32, u32),
        #[values(0, 1, 2, 3, 4)] shape: u32,
    ) -> Result<(), GpuError> {
        let Some(ctx) = GpuContext::global() else {
            return Ok(());
        };
        let m = mask(size.0, size.1, shape);
        let chain = ctx.chain().then_distance_transform();
        let out = chain.run(&ctx.upload(&m)?)?.download::<Rgba<u8>>()?;
        assert_eq!(bytes(&distance_values(&out)), expected(&m));
        Ok(())
    }

    #[test]
    fn sides_and_layouts_the_shaders_cannot_take_are_refused() {
        assert_eq!(DistanceColumns.output_size(MAX_SIDE + 1, 1), (0, 0));
        assert_eq!(DistanceRows.output_size(1, MAX_SIDE + 1), (0, 0));
        assert_eq!(DistanceRows.output_size(7, 3), (7, 3));
        assert_eq!(DistanceColumns.output_channels(GpuChannels::Rgba), None);
        assert_eq!(DistanceRows.output_channels(GpuChannels::Gray), None);
    }
}
