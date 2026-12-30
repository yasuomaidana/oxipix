//! Median filters on resident pictures. CPU twin: [`oxipix_imgproc::median::median_blur`].

use image::{GrayImage, RgbaImage};
use oxipix_imgproc::median::median_blur;

use crate::GpuChannels;
use crate::op::GpuOp;
use crate::op::sealed::{Kernel, KernelId, Step};

/// The pass of either window: the shader reads the layout from the size of its source.
fn step(kernel: KernelId, width: u32, height: u32) -> Step {
    let dims = [width, height, 0u32, 0u32];
    Step {
        kernel,
        uniforms: vec![bytemuck::cast_slice(&dims).to_vec()],
        tables: Vec::new(),
        // Grey pictures use the first `ceil(width / 4)` invocations of each row.
        grid: (width, height),
    }
}

fn twin(pixels: &[u8], width: u32, height: u32, channels: GpuChannels, radius: u32) -> Vec<u8> {
    let data = pixels.to_vec();
    match channels {
        GpuChannels::Gray => GrayImage::from_raw(width, height, data)
            .map(|image| median_blur(&image, radius).into_raw()),
        GpuChannels::Rgba => RgbaImage::from_raw(width, height, data)
            .map(|image| median_blur(&image, radius).into_raw()),
    }
    .expect("buffer matches dimensions")
}

/// One operation per window side: they differ only in the pipeline and the radius of the CPU twin.
macro_rules! median_op {
    ($(#[$doc:meta])* $name:ident, $kernel:expr, $radius:literal) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $name;

        impl Kernel for $name {
            fn step(&self, width: u32, height: u32) -> Step {
                step($kernel, width, height)
            }

            fn cpu(&self, pixels: &[u8], width: u32, height: u32, channels: GpuChannels) -> Vec<u8> {
                twin(pixels, width, height, channels, $radius)
            }
        }

        impl GpuOp for $name {
            fn output_channels(&self, input: GpuChannels) -> Option<GpuChannels> {
                Some(input)
            }
        }
    };
}

median_op!(
    /// Median over 3x3 windows, per channel (alpha included), with repeated edge pixels. Gray and RGBA.
    /// CPU twin: [`oxipix_imgproc::median::median_blur`] with radius 1.
    MedianBlur3x3,
    KernelId::Median3x3,
    1
);
median_op!(
    /// Median over 5x5 windows, per channel (alpha included), with repeated edge pixels. Gray and RGBA.
    /// CPU twin: [`oxipix_imgproc::median::median_blur`] with radius 2.
    MedianBlur5x5,
    KernelId::Median5x5,
    2
);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuContext, GpuImage};
    use image::{ImageBuffer, Luma, Rgba};
    use rstest::rstest;

    /// Deterministic bytes with every value in them.
    fn noise(len: usize) -> Vec<u8> {
        let mut state = 0x9E37_79B9_u32;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 24) as u8
            })
            .collect()
    }

    fn read(image: &GpuImage) -> Vec<u8> {
        match image.channels() {
            GpuChannels::Gray => image.download::<Luma<u8>>().map(ImageBuffer::into_raw),
            GpuChannels::Rgba => image.download::<Rgba<u8>>().map(ImageBuffer::into_raw),
        }
        .expect("readback")
    }

    fn upload(ctx: &GpuContext, pixels: Vec<u8>, w: u32, h: u32, cn: GpuChannels) -> GpuImage {
        match cn {
            GpuChannels::Gray => ctx.upload(&GrayImage::from_raw(w, h, pixels).expect("size")),
            GpuChannels::Rgba => ctx.upload(&RgbaImage::from_raw(w, h, pixels).expect("size")),
        }
        .expect("upload")
    }

    /// Single operations and a chain of both, which reuses the buffers, equal the CPU twins byte for byte.
    #[rstest]
    fn the_shaders_equal_the_cpu_twins(
        #[values((1, 1), (1, 7), (2, 3), (5, 4), (17, 9), (64, 33), (131, 70))] size: (u32, u32),
        #[values(GpuChannels::Gray, GpuChannels::Rgba)] channels: GpuChannels,
    ) {
        let Some(ctx) = GpuContext::global() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let (w, h) = size;
        let pixels = noise((w * h * u32::from(channels.count())) as usize);
        let input = upload(ctx, pixels.clone(), w, h, channels);
        let small = MedianBlur3x3.run_cpu(&pixels, w, h, channels).expect("cpu");
        let large = MedianBlur5x5.run_cpu(&pixels, w, h, channels).expect("cpu");
        let chained = MedianBlur5x5.run_cpu(&small, w, h, channels).expect("cpu");
        let run = |chain: crate::GpuChain<'_>| read(&chain.run(&input).expect("run"));
        assert_eq!(run(ctx.chain().then(MedianBlur3x3)), small);
        assert_eq!(run(ctx.chain().then(MedianBlur5x5)), large);
        assert_eq!(
            run(ctx.chain().then(MedianBlur3x3).then(MedianBlur5x5)),
            chained
        );
    }
}
