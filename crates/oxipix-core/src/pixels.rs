//! RGBA pixels to byte planes. Internal to the `oxipix` crates: no stability promise.

pub(crate) mod simd;

use image::RgbaImage;

/// Red, green, blue and alpha.
pub type Rgba = [u8; 4];

/// The pixels of `img`, whose buffer may be longer than the picture.
#[must_use]
pub fn pixels(img: &RgbaImage) -> &[Rgba] {
    let count = img.width() as usize * img.height() as usize;
    &img.as_raw().as_chunks().0[..count]
}

/// Pixels per block of [`deinterleave`].
#[cfg(target_arch = "aarch64")]
pub(crate) const BLOCK: usize = 64;

/// The four planes of a block of pixels.
///
/// The length matters: the compiler unrolls a loop over 32 pixels first and then moves single bytes. From 64 it makes
/// vectors of the loop, with one structure load (`ld4`) per vector on aarch64.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub(crate) fn deinterleave(pixels: &[Rgba; BLOCK]) -> [[u8; BLOCK]; 4] {
    let mut planes = [[0; BLOCK]; 4];
    for i in 0..BLOCK {
        for k in 0..4 {
            planes[k][i] = pixels[i][k];
        }
    }
    planes
}
