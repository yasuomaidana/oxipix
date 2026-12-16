//! The body of [`in_range_hsv`](super::threshold::in_range_hsv): pixels are split into planes a block at a time, so
//! that the compiler vectorises the integer HSV conversion and the range test.

use super::threshold::HsvRange;

/// Pixels handled together.
pub(super) const BLOCK: usize = 32;

/// One channel, or one property, of a block of pixels.
type Plane = [u8; BLOCK];

/// Hue, spread (largest channel minus smallest) and value of a block. Saturation is not computed: comparing it with
/// a threshold needs no division.
struct Block {
    hue: Plane,
    spread: Plane,
    value: Plane,
}

/// Hue (0..=255 around the circle) of one pixel, as [`rgb_to_hsv_full`](super::threshold::rgb_to_hsv_full) computes it.
///
/// The quotient is taken in `f32`, which vectorises where integer division does not. Truncating it is exact: both
/// operands are integers below 2^17, so a quotient that is not whole is at least 1/1530 away from a whole number,
/// far more than the rounding error. A grey pixel has `r == g == b`, so its difference is 0 and its hue 0.
#[inline(always)]
fn hue(r: u8, g: u8, b: u8, high: u8, spread: u8) -> u8 {
    let (from_red, from_green) = (high == r, high == g);
    let (r, g, b) = (i16::from(r), i16::from(g), i16::from(b));
    let (difference, offset) = if from_red {
        (g - b, 0)
    } else if from_green {
        (b - r, 256 / 3)
    } else {
        (r - g, 512 / 3)
    };
    let sixfold = (6 * u16::from(spread)).max(1);
    let sector = (f32::from(difference) * 256.0 / f32::from(sixfold)) as i32;
    (sector + offset) as u8
}

#[inline(always)]
fn convert(pixels: &[[u8; 3]; BLOCK]) -> Block {
    let r: Plane = std::array::from_fn(|i| pixels[i][0]);
    let g: Plane = std::array::from_fn(|i| pixels[i][1]);
    let b: Plane = std::array::from_fn(|i| pixels[i][2]);
    let value: Plane = std::array::from_fn(|i| r[i].max(g[i]).max(b[i]));
    let spread: Plane = std::array::from_fn(|i| value[i] - r[i].min(g[i]).min(b[i]));
    let hue: Plane = std::array::from_fn(|i| hue(r[i], g[i], b[i], value[i], spread[i]));
    Block { hue, spread, value }
}

/// 255 where the block's colour is inside any of `ranges`.
///
/// The hue test is one wrapping subtraction, which covers ranges that wrap through 0. The saturation
/// `spread * 255 / value`, rounded down, is at least `s` exactly when `spread * 255 >= s * value`; black has no
/// saturation, so it passes only `s == 0`, which the `max(1)` keeps true.
#[inline(always)]
fn select(block: &Block, ranges: &[HsvRange]) -> Plane {
    let mut mask = [0u8; BLOCK];
    for range in ranges {
        let span = range.hue_high.wrapping_sub(range.hue_low);
        let saturation = u16::from(range.saturation);
        for (i, out) in mask.iter_mut().enumerate() {
            let value = block.value[i];
            let inside = (block.hue[i].wrapping_sub(range.hue_low) <= span)
                & (value >= range.value)
                & (u16::from(block.spread[i]) * 255 >= saturation * u16::from(value.max(1)));
            *out |= u8::from(inside).wrapping_neg();
        }
    }
    mask
}

/// Writes the mask of the packed RGB pixels `rgb` (at most [`BLOCK`] of them) to the start of the result.
#[inline(always)]
pub(super) fn mask_block(rgb: &[u8], ranges: &[HsvRange]) -> Plane {
    let pixels = rgb.as_chunks::<3>().0;
    match <&[[u8; 3]; BLOCK]>::try_from(pixels) {
        Ok(full) => select(&convert(full), ranges),
        Err(_) => {
            let mut padded = [[0u8; 3]; BLOCK];
            padded[..pixels.len()].copy_from_slice(pixels);
            select(&convert(&padded), ranges)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::threshold::rgb_to_hsv_full;
    use super::*;

    /// Every one of the 2^24 colours: the hue of the block kernel, and the two numbers its saturation test uses,
    /// are those of the scalar conversion.
    #[test]
    fn every_colour_converts_as_the_scalar_definition() {
        for first in (0..1u32 << 24).step_by(BLOCK) {
            let pixels: [[u8; 3]; BLOCK] = std::array::from_fn(|i| {
                let [_, r, g, b] = (first + i as u32).to_be_bytes();
                [r, g, b]
            });
            let block = convert(&pixels);
            for (i, &[r, g, b]) in pixels.iter().enumerate() {
                let (h, s, v) = rgb_to_hsv_full(r, g, b);
                let kernel_s = u32::from(block.spread[i]) * 255 / u32::from(block.value[i].max(1));
                assert_eq!(
                    (block.hue[i], kernel_s, block.value[i]),
                    (h, u32::from(s), v)
                );
            }
        }
    }

    #[test]
    fn a_short_block_selects_its_own_pixels() {
        let any = HsvRange {
            hue_low: 0,
            hue_high: 255,
            saturation: 0,
            value: 1,
        };
        let mask = mask_block(&[9, 9, 9, 0, 0, 0, 7, 7, 7], &[any]);
        assert_eq!(mask[..3], [255, 0, 255]);
    }
}
