//! Pictures shared by the tests of the warps.

use image::{Rgba, RgbaImage};

/// A picture with no two neighbouring pixels alike.
pub fn picture(width: u32, height: u32) -> RgbaImage {
    RgbaImage::from_fn(width, height, |x, y| {
        let noise = x.wrapping_mul(2_654_435_761) ^ y.wrapping_mul(40_503);
        Rgba((noise ^ (noise >> 13)).to_le_bytes())
    })
}
