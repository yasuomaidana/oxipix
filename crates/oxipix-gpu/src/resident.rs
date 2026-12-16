//! Images that stay in GPU memory between operations.

use std::borrow::Cow;
use std::ops::Deref;
use std::sync::Arc;

use image::{ImageBuffer, Luma, Pixel, Rgba};

use super::pool::{Gpu, PooledBuffer};
use super::{GpuContext, GpuError};

/// Channel layout of a [`GpuImage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuChannels {
    /// One 8-bit grey channel, four pixels per `u32`.
    Gray,
    /// Four 8-bit channels, one pixel per `u32`.
    Rgba,
}

impl GpuChannels {
    /// Number of channels: 1 or 4.
    #[must_use]
    pub fn count(self) -> u8 {
        match self {
            Self::Gray => 1,
            Self::Rgba => 4,
        }
    }

    /// `u32` words in one row of `width` pixels.
    #[must_use]
    pub fn words_per_row(self, width: u32) -> u32 {
        match self {
            Self::Gray => width.div_ceil(4),
            Self::Rgba => width,
        }
    }

    /// Bytes of the packed buffer; zero for an empty image. Saturates instead of overflowing.
    pub(crate) fn buffer_len(self, width: u32, height: u32) -> u64 {
        (u64::from(self.words_per_row(width)) * u64::from(height)).saturating_mul(4)
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Pixel types a [`GpuImage`] can hold: `Luma<u8>` and `Rgba<u8>`. Sealed.
pub trait GpuPixel: Pixel<Subpixel = u8> + sealed::Sealed {
    /// The layout this pixel type is stored in.
    const CHANNELS: GpuChannels;
}

impl sealed::Sealed for Luma<u8> {}
impl GpuPixel for Luma<u8> {
    const CHANNELS: GpuChannels = GpuChannels::Gray;
}
impl sealed::Sealed for Rgba<u8> {}
impl GpuPixel for Rgba<u8> {
    const CHANNELS: GpuChannels = GpuChannels::Rgba;
}

/// An 8-bit image resident in a GPU storage buffer.
///
/// # Packed layout
///
/// The buffer is an `array<u32>` of `words_per_row * height` words, rows top to bottom, with no padding other
/// than the one below. Bytes are in little-endian order inside a word.
///
/// - [`GpuChannels::Rgba`]: `words_per_row = width`; word `y * words_per_row + x` holds
///   `r | g << 8 | b << 16 | a << 24`.
/// - [`GpuChannels::Gray`]: `words_per_row = ceil(width / 4)`; pixel `(x, y)` is
///   `(word[y * words_per_row + x / 4] >> (8 * (x % 4))) & 0xFF`. Every row starts on a new word, so the last
///   word of a row has up to three padding bytes. They are zero after an upload and unspecified after an
///   operation: readers must not depend on them. A kernel writing this layout should write whole words (one
///   invocation per word), because invocations sharing a word would race.
///
/// An image with a zero width or height has no buffer. The buffer comes from the context's pool and returns
/// to it when the image is dropped. The image keeps the device alive, so it may outlive its context.
pub struct GpuImage {
    gpu: Arc<Gpu>,
    buffer: Option<PooledBuffer>,
    width: u32,
    height: u32,
    channels: GpuChannels,
}

impl GpuContext {
    /// An image of the given shape whose pixels are unspecified, as a destination for operations.
    ///
    /// # Errors
    ///
    /// [`GpuError::TooLarge`] when the packed buffer exceeds the device limits.
    pub fn create_image(
        &self,
        width: u32,
        height: u32,
        channels: GpuChannels,
    ) -> Result<GpuImage, GpuError> {
        let len = channels.buffer_len(width, height);
        self.gpu.check_size(len)?;
        Ok(GpuImage {
            gpu: Arc::clone(&self.gpu),
            buffer: (len > 0).then(|| self.gpu.storage(len)),
            width,
            height,
            channels,
        })
    }

    /// Copies `image` into GPU memory.
    ///
    /// # Errors
    ///
    /// [`GpuError::TooLarge`] when the packed buffer exceeds the device limits.
    pub fn upload<P, C>(&self, image: &ImageBuffer<P, C>) -> Result<GpuImage, GpuError>
    where
        P: GpuPixel,
        C: Deref<Target = [u8]>,
    {
        let (width, height) = image.dimensions();
        let resident = self.create_image(width, height, P::CHANNELS)?;
        if let Some(buffer) = &resident.buffer {
            let row = width as usize * usize::from(P::CHANNELS.count());
            let pixels = &image.as_raw()[..row * height as usize];
            self.gpu.write(buffer, &pack(pixels, row));
        }
        Ok(resident)
    }
}

impl GpuImage {
    /// Width in pixels.
    #[must_use]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Height in pixels.
    #[must_use]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Channel layout.
    #[must_use]
    pub fn channels(&self) -> GpuChannels {
        self.channels
    }

    pub(crate) fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    pub(crate) fn shape(&self) -> (u32, u32, GpuChannels) {
        (self.width, self.height, self.channels)
    }

    /// The buffer of an image known to be non-empty.
    pub(crate) fn buffer(&self) -> &wgpu::Buffer {
        self.buffer.as_ref().expect("the image is not empty")
    }

    /// A new image of the same shape, filled by a copy recorded into `encoder`.
    pub(crate) fn record_copy(
        &self,
        context: &GpuContext,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<GpuImage, GpuError> {
        let copy = context.create_image(self.width, self.height, self.channels)?;
        if let (Some(from), Some(to)) = (&self.buffer, &copy.buffer) {
            encoder.copy_buffer_to_buffer(from, 0, to, 0, from.size());
        }
        Ok(copy)
    }

    /// The pixels of a non-empty image as tightly packed rows, blocking the thread.
    #[cfg(all(feature = "imgproc", not(target_arch = "wasm32")))]
    pub(crate) fn bytes_blocking(&self) -> Result<Vec<u8>, GpuError> {
        let len = self.channels.buffer_len(self.width, self.height);
        let packed = self
            .gpu
            .read_blocking(self.gpu.encoder(), self.buffer(), len)?;
        let row = self.width as usize * usize::from(self.channels.count());
        Ok(unpack(packed, row, self.words_per_row() as usize * 4))
    }

    /// `u32` words in one row of the buffer.
    #[must_use]
    pub fn words_per_row(&self) -> u32 {
        self.channels.words_per_row(self.width)
    }

    /// Copies the image back, blocking the thread. `P` must match [`GpuImage::channels`].
    /// Not available on `wasm32`: use [`GpuImage::download_async`] there.
    ///
    /// # Errors
    ///
    /// As [`GpuImage::download_async`].
    #[cfg(not(target_arch = "wasm32"))]
    pub fn download<P: GpuPixel>(&self) -> Result<ImageBuffer<P, Vec<u8>>, GpuError> {
        pollster::block_on(self.download_async())
    }

    /// Copies the image back without blocking the browser. `P` must match [`GpuImage::channels`].
    ///
    /// On native targets the future waits for the device when it is first polled.
    ///
    /// # Errors
    ///
    /// [`GpuError::InvalidInput`] (with `len` the packed buffer length) when `P` has another channel count, and
    /// [`GpuError::Execution`] when the readback fails.
    pub async fn download_async<P: GpuPixel>(&self) -> Result<ImageBuffer<P, Vec<u8>>, GpuError> {
        let (width, height) = (self.width, self.height);
        let len = self.channels.buffer_len(width, height);
        if P::CHANNELS != self.channels {
            return Err(GpuError::InvalidInput {
                width,
                height,
                len: len as usize,
            });
        }
        let pixels = match &self.buffer {
            Some(buffer) => {
                let packed = self.gpu.read(self.gpu.encoder(), buffer, len).await?;
                let row = width as usize * usize::from(self.channels.count());
                let stride = self.words_per_row() as usize * 4;
                unpack(packed, row, stride)
            }
            None => Vec::new(),
        };
        Ok(ImageBuffer::from_raw(width, height, pixels).expect("length matches dimensions"))
    }
}

/// Zero-pads every row of `row` bytes to a multiple of 4.
fn pack(pixels: &[u8], row: usize) -> Cow<'_, [u8]> {
    let stride = row.next_multiple_of(4);
    if stride == row {
        return Cow::Borrowed(pixels);
    }
    let mut out = vec![0u8; pixels.len() / row * stride];
    for (src, dst) in pixels.chunks_exact(row).zip(out.chunks_exact_mut(stride)) {
        dst[..row].copy_from_slice(src);
    }
    Cow::Owned(out)
}

/// Removes the padding of [`pack`] in place.
fn unpack(mut packed: Vec<u8>, row: usize, stride: usize) -> Vec<u8> {
    if stride != row {
        let rows = packed.len() / stride;
        for y in 1..rows {
            packed.copy_within(y * stride..y * stride + row, y * row);
        }
        packed.truncate(rows * row);
    }
    packed
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, RgbaImage};
    use rstest::rstest;

    #[rstest]
    #[case::gray(GpuChannels::Gray, 1, 5, 2, 24)]
    #[case::rgba(GpuChannels::Rgba, 4, 5, 5, 60)]
    fn layout_of_a_5x3_image(
        #[case] channels: GpuChannels,
        #[case] count: u8,
        #[case] width: u32,
        #[case] words: u32,
        #[case] len: u64,
    ) {
        assert_eq!(channels.count(), count);
        assert_eq!(channels.words_per_row(width), words);
        assert_eq!(channels.buffer_len(width, 3), len);
        assert_eq!(channels.buffer_len(0, 3), 0);
        assert!(channels.buffer_len(u32::MAX, u32::MAX) > 1 << 62);
    }

    #[test]
    fn grey_rows_are_padded_with_zeros_and_unpadded_again() {
        let pixels = [1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        let packed = pack(&pixels, 5);
        assert_eq!(*packed, [1, 2, 3, 4, 5, 0, 0, 0, 6, 7, 8, 9, 10, 0, 0, 0]);
        assert_eq!(unpack(packed.into_owned(), 5, 8), pixels);
        assert!(matches!(pack(&pixels[..8], 4), Cow::Borrowed(_)));
    }

    #[test]
    fn images_round_trip_and_reject_the_wrong_pixel_type() {
        let Some(ctx) = GpuContext::global() else {
            eprintln!("skipped: no GPU adapter");
            return;
        };
        let grey = GrayImage::from_fn(7, 3, |x, y| Luma([(y * 7 + x) as u8]));
        let resident = ctx.upload(&grey).unwrap();
        assert_eq!((resident.width(), resident.height()), (7, 3));
        assert_eq!(resident.channels(), GpuChannels::Gray);
        assert_eq!(resident.words_per_row(), 2);
        assert_eq!(resident.download::<Luma<u8>>().unwrap(), grey);
        assert!(matches!(
            resident.download::<Rgba<u8>>(),
            Err(GpuError::InvalidInput { len: 24, .. })
        ));
        let colour = RgbaImage::from_pixel(3, 2, Rgba([1, 2, 3, 4]));
        let back = pollster::block_on(ctx.upload(&colour).unwrap().download_async());
        assert_eq!(back.unwrap(), colour);
        let empty = ctx.create_image(0, 9, GpuChannels::Rgba).unwrap();
        assert_eq!(empty.download::<Rgba<u8>>().unwrap().dimensions(), (0, 9));
    }
}
