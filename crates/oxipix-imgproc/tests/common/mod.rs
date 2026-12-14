//! Helpers shared by the golden tests.

/// A 32-bit integer hash (the mixer of the golden-picture generators).
pub fn mix32(mut z: u32) -> u32 {
    z ^= z >> 16;
    z = z.wrapping_mul(0x7feb_352d);
    z ^= z >> 15;
    z = z.wrapping_mul(0x846c_a68b);
    z ^ (z >> 16)
}
