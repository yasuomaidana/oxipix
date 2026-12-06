//! The only `unsafe` code of the FAST kernel: unchecked ring access and the AVX2 lanes.

#[cfg(target_arch = "x86_64")]
mod avx2;
mod ring;

pub(super) use ring::Ring;

use super::fast::Scan;
use super::features::Corner;
use std::ops::Range;

/// A kernel that lists the corners of some rows.
pub(super) type RowsFn = fn(&Scan<'_>, Range<usize>, bool) -> Vec<Corner>;

/// The AVX2 kernel, when the CPU has AVX2 and `len` positions per row fill a 32-byte vector.
#[cfg(target_arch = "x86_64")]
pub(super) fn avx2_rows(len: usize) -> Option<RowsFn> {
    (len >= avx2::LANES && std::arch::is_x86_feature_detected!("avx2")).then_some(avx2::rows)
}

/// No AVX2 off x86_64.
#[cfg(not(target_arch = "x86_64"))]
pub(super) fn avx2_rows(_len: usize) -> Option<RowsFn> {
    None
}
