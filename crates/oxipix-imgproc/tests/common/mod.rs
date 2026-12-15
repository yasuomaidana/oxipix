//! Helpers shared by the golden tests.
#![allow(dead_code)]

/// A 32-bit integer hash (the mixer of the golden-picture generators).
pub fn mix32(mut z: u32) -> u32 {
    z ^= z >> 16;
    z = z.wrapping_mul(0x7feb_352d);
    z ^= z >> 15;
    z = z.wrapping_mul(0x846c_a68b);
    z ^ (z >> 16)
}

/// FNV-1a 64 of `bytes`.
pub fn fnv(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325;
    for &byte in bytes {
        hash = (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The byte at element index `i` of a `w * h * cn` picture is `mix32(seed + i * G) >> 24`.
pub fn noise(w: usize, h: usize, cn: usize, seed: u32) -> Vec<u8> {
    (0..w * h * cn)
        .map(|i| (mix32(seed.wrapping_add((i as u32).wrapping_mul(0x9e37_79b9))) >> 24) as u8)
        .collect()
}
