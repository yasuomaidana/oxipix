//! The extreme of several byte slices, one 16-lane vector of each at a time: NEON on arm64, SSE2 on x86-64 and
//! plain arrays elsewhere. Every pass of rectangular erosion and dilation is this fold.

use crate::bands::OutBuf;

/// Lanes of one vector.
const LANES: usize = 16;

/// The vector and its three operations on each architecture.
#[cfg(target_arch = "aarch64")]
mod vector {
    use std::arch::aarch64::{uint8x16_t, vld1q_u8, vmaxq_u8, vminq_u8, vst1q_u8};

    pub(super) type Vector = uint8x16_t;

    /// # Safety
    /// `from` must be readable for 16 bytes.
    #[inline(always)]
    pub(super) unsafe fn load(from: *const u8) -> Vector {
        // SAFETY: the caller's contract; NEON is part of the arm64 baseline.
        unsafe { vld1q_u8(from) }
    }

    /// # Safety
    /// `to` must be writable for 16 bytes.
    #[inline(always)]
    pub(super) unsafe fn store(to: *mut u8, value: Vector) {
        // SAFETY: the caller's contract.
        unsafe { vst1q_u8(to, value) }
    }

    #[inline(always)]
    pub(super) fn pick<const MAX: bool>(a: Vector, b: Vector) -> Vector {
        // SAFETY: NEON is part of the arm64 baseline.
        unsafe { if MAX { vmaxq_u8(a, b) } else { vminq_u8(a, b) } }
    }
}

#[cfg(target_arch = "x86_64")]
mod vector {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_max_epu8, _mm_min_epu8, _mm_storeu_si128,
    };

    pub(super) type Vector = __m128i;

    /// # Safety
    /// `from` must be readable for 16 bytes.
    #[inline(always)]
    pub(super) unsafe fn load(from: *const u8) -> Vector {
        // SAFETY: the caller's contract; the load needs no alignment and SSE2 is part of the baseline.
        unsafe { _mm_loadu_si128(from.cast()) }
    }

    /// # Safety
    /// `to` must be writable for 16 bytes.
    #[inline(always)]
    pub(super) unsafe fn store(to: *mut u8, value: Vector) {
        // SAFETY: the caller's contract; the store needs no alignment.
        unsafe { _mm_storeu_si128(to.cast(), value) }
    }

    // The choice stays on one line: a test binary that only erodes would otherwise leave the line of the maximum
    // unrun, which the line coverage gate counts as missed.
    #[rustfmt::skip]
    #[inline(always)]
    pub(super) fn pick<const MAX: bool>(a: Vector, b: Vector) -> Vector {
        // SAFETY: SSE2 is part of the x86-64 baseline.
        unsafe { if MAX { _mm_max_epu8(a, b) } else { _mm_min_epu8(a, b) } }
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
mod vector {
    pub(super) type Vector = [u8; 16];

    /// # Safety
    /// `from` must be readable for 16 bytes.
    #[inline(always)]
    pub(super) unsafe fn load(from: *const u8) -> Vector {
        // SAFETY: the caller's contract; an array of bytes needs no alignment.
        unsafe { from.cast::<Vector>().read() }
    }

    /// # Safety
    /// `to` must be writable for 16 bytes.
    #[inline(always)]
    pub(super) unsafe fn store(to: *mut u8, value: Vector) {
        // SAFETY: the caller's contract.
        unsafe { to.cast::<Vector>().write(value) }
    }

    #[inline(always)]
    pub(super) fn pick<const MAX: bool>(a: Vector, b: Vector) -> Vector {
        std::array::from_fn(|i| super::byte::<MAX>(a[i], b[i]))
    }
}

/// The minimum of two bytes, or with `MAX` their maximum.
#[inline(always)]
fn byte<const MAX: bool>(a: u8, b: u8) -> u8 {
    if MAX { a.max(b) } else { a.min(b) }
}

/// Folds the [`LANES`] bytes from `at` of every source into `out`.
///
/// # Safety
/// Every source must be at least `at + LANES` bytes long, and `out` writable for as many.
#[inline(always)]
unsafe fn block<const MAX: bool, const N: usize>(srcs: &[&[u8]; N], out: *mut u8, at: usize) {
    // SAFETY: the caller's contract covers every load and the store.
    unsafe {
        let mut acc = vector::load(srcs[0].as_ptr().add(at));
        for src in &srcs[1..] {
            acc = vector::pick::<MAX>(acc, vector::load(src.as_ptr().add(at)));
        }
        vector::store(out.add(at), acc);
    }
}

/// `out[i]` = the minimum of `srcs[k][i]` over every source, or with `MAX` the maximum, for `len` bytes.
///
/// # Safety
/// `out` must be writable for `len` bytes and overlap no source.
///
/// # Panics
///
/// Panics when there is no source or one is shorter than `len`.
#[inline(always)]
unsafe fn fold_raw<const MAX: bool, const N: usize>(srcs: [&[u8]; N], out: *mut u8, len: usize) {
    assert!(N > 0 && srcs.iter().all(|src| src.len() >= len));
    if len < LANES {
        for i in 0..len {
            let value = srcs[1..]
                .iter()
                .fold(srcs[0][i], |v, src| byte::<MAX>(v, src[i]));
            // SAFETY: `i < len`, and the caller's contract.
            unsafe { out.add(i).write(value) };
        }
        return;
    }
    // Two sources take four vectors a turn, as the row and column filters of OpenCV do. With one, a turn is so short
    // that its speed depends on where the linker puts it: on x86_64 processors of AMD the same instructions took a
    // fifth to two fifths more time when the loop lay across two cache lines, which unrelated code decides.
    let vectors = if N == 2 { 4 } else { 1 };
    let mut at = 0;
    while at + vectors * LANES <= len {
        for k in 0..vectors {
            // SAFETY: `at + vectors * LANES <= len`, and no source is shorter than `len`.
            unsafe { block::<MAX, N>(&srcs, out, at + k * LANES) };
        }
        at += vectors * LANES;
    }
    while at + LANES <= len {
        // SAFETY: `at + LANES <= len`, and no source is shorter than `len`.
        unsafe { block::<MAX, N>(&srcs, out, at) };
        at += LANES;
    }
    if at < len {
        // One more block that ends at the last byte; combining a byte twice does not change it.
        // SAFETY: as above, with `len >= LANES`.
        unsafe { block::<MAX, N>(&srcs, out, len - LANES) };
    }
}

/// `out[i]` = the minimum of `srcs[k][i]` over every source, or with `MAX` the maximum, for the whole of `out`.
/// Each source is read once, however many there are.
///
/// # Panics
///
/// Panics when there is no source or one is shorter than `out`.
#[inline(always)]
pub(in super::super) fn fold<const MAX: bool, const N: usize>(srcs: [&[u8]; N], out: &mut [u8]) {
    // SAFETY: `out` is exclusively borrowed, so it overlaps no source and holds `len` bytes.
    unsafe { fold_raw::<MAX, N>(srcs, out.as_mut_ptr(), out.len()) }
}

/// [`fold`] into a buffer that has not been written yet.
///
/// # Panics
///
/// As [`fold`].
#[inline(always)]
pub(in super::super) fn fold_into<'a, const MAX: bool, const N: usize>(
    srcs: [&[u8]; N],
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let len = out.len();
    // SAFETY: `out` is exclusively borrowed for `len` bytes, and `fold_raw` writes every one of them.
    unsafe {
        fold_raw::<MAX, N>(srcs, out.as_mut_ptr(), len);
        out.assume_init()
    }
}

/// Vectors folded side by side by [`fold_strided_raw`]: enough that the loads, not the chain of dependent
/// minima of one vector, set the pace.
const WIDE: usize = 8;

/// `tail` of [`fold_strided_raw`] when there is no extra source.
const NO_TAIL: usize = usize::MAX;

/// `out[i]` = the extreme of `base[k * stride + i]` over `k < count`, for `len` bytes: a fold of
/// sources that are evenly spaced, which saves the table of their addresses.
///
/// # Safety
/// `base` must be readable up to `(count - 1) * stride + len`, `out` writable for `len` bytes and overlap none of
/// it; `count > 0`.
#[inline(always)]
unsafe fn fold_strided_raw<const MAX: bool>(
    base: *const u8,
    stride: usize,
    count: usize,
    out: *mut u8,
    len: usize,
    tail: usize,
) {
    if len < LANES {
        for i in 0..len {
            // SAFETY: every read is inside the span the caller promised.
            let value = (1..count)
                .map(|k| k * stride)
                .chain((tail != NO_TAIL).then_some(tail))
                .fold(unsafe { base.add(i).read() }, |v, k| {
                    byte::<MAX>(v, unsafe { base.add(k + i).read() })
                });
            // SAFETY: `i < len`.
            unsafe { out.add(i).write(value) };
        }
        return;
    }
    let mut at = 0;
    while at + WIDE * LANES <= len {
        // SAFETY: `at + WIDE * LANES <= len`, inside the promised span.
        unsafe { strided_vectors::<MAX, WIDE>(base, stride, count, tail, out, at) };
        at += WIDE * LANES;
    }
    while at < len {
        // SAFETY: the block is moved back to end at `len`; it overlaps the last one and recombines bytes harmlessly.
        unsafe { strided_vectors::<MAX, 1>(base, stride, count, tail, out, at.min(len - LANES)) };
        at += LANES;
    }
}

/// `V` vectors from `at` of the fold of [`fold_strided_raw`].
///
/// # Safety
/// As [`fold_strided_raw`], for the `V * LANES` bytes from `at`.
#[inline(always)]
unsafe fn strided_vectors<const MAX: bool, const V: usize>(
    base: *const u8,
    stride: usize,
    count: usize,
    tail: usize,
    out: *mut u8,
    at: usize,
) {
    // SAFETY: the caller's contract covers every load and store.
    unsafe {
        let first = base.add(at);
        let mut acc = std::array::from_fn::<_, V, _>(|k| vector::load(first.add(k * LANES)));
        let offsets = (1..count)
            .map(|j| j * stride)
            .chain((tail != NO_TAIL).then_some(tail));
        for offset in offsets {
            let from = first.add(offset);
            for (k, a) in acc.iter_mut().enumerate() {
                *a = vector::pick::<MAX>(*a, vector::load(from.add(k * LANES)));
            }
        }
        for (k, a) in acc.into_iter().enumerate() {
            vector::store(out.add(at + k * LANES), a);
        }
    }
}

/// `V` vectors from `at` of [`fold_pair`].
///
/// # Safety
/// The `V * LANES` bytes from `at` must be readable in the `count` slices and in both `ends`, and writable in both
/// `outs`.
#[inline(always)]
unsafe fn pair_vectors<const MAX: bool, const V: usize>(
    base: *const u8,
    stride: usize,
    count: usize,
    ends: [*const u8; 2],
    outs: [*mut u8; 2],
    at: usize,
) {
    // SAFETY: the caller's contract covers every load and store.
    unsafe {
        let first = base.add(at);
        let mut acc = std::array::from_fn::<_, V, _>(|k| vector::load(first.add(k * LANES)));
        for j in 1..count {
            let from = first.add(j * stride);
            for (k, a) in acc.iter_mut().enumerate() {
                *a = vector::pick::<MAX>(*a, vector::load(from.add(k * LANES)));
            }
        }
        for (end, out) in ends.into_iter().zip(outs) {
            for (k, &a) in acc.iter().enumerate() {
                let last = vector::load(end.add(at + k * LANES));
                vector::store(out.add(at + k * LANES), vector::pick::<MAX>(a, last));
            }
        }
    }
}

/// Two windows that share all but one slice each: with `common` the extreme of the `count` slices that start at
/// `base`, `stride` bytes apart, `outs[i]` becomes the extreme of `common` and `ends[i]`. The shared slices are read
/// once.
///
/// # Panics
///
/// Panics when `count` is 0, the two outputs differ in length, or `base` or an end is shorter than the slices.
#[inline(always)]
pub(in super::super) fn fold_pair<const MAX: bool>(
    base: &[u8],
    stride: usize,
    count: usize,
    ends: [&[u8]; 2],
    outs: [&mut [u8]; 2],
) {
    let len = outs[0].len();
    assert!(count > 0 && base.len() >= (count - 1) * stride + len);
    assert!(outs[1].len() == len && ends.iter().all(|end| end.len() >= len));
    if len < LANES {
        for (end, out) in ends.into_iter().zip(outs) {
            for (i, o) in out.iter_mut().enumerate() {
                let common = (0..count).map(|j| base[j * stride + i]);
                *o = common.fold(end[i], byte::<MAX>);
            }
        }
        return;
    }
    let (base, ends) = (base.as_ptr(), ends.map(<[u8]>::as_ptr));
    let outs = outs.map(<[u8]>::as_mut_ptr);
    let mut at = 0;
    while at + WIDE * LANES <= len {
        // SAFETY: `at + WIDE * LANES <= len`, and every slice holds `len` bytes (asserted).
        unsafe { pair_vectors::<MAX, WIDE>(base, stride, count, ends, outs, at) };
        at += WIDE * LANES;
    }
    while at < len {
        // SAFETY: as above; the last block is moved back to end at `len` and recombines bytes harmlessly.
        unsafe { pair_vectors::<MAX, 1>(base, stride, count, ends, outs, at.min(len - LANES)) };
        at += LANES;
    }
}

/// The extreme of the `count` slices of `out.len()` bytes that start at `base`, `stride` bytes apart, and of one
/// more slice, the one that starts at `tail`.
///
/// # Panics
///
/// Panics when `count` is 0 or `base` is shorter than the slices.
#[inline(always)]
pub(in super::super) fn fold_strided_tail_into<'a, const MAX: bool>(
    base: &[u8],
    stride: usize,
    count: usize,
    tail: usize,
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let len = out.len();
    assert!(count > 0 && base.len() >= ((count - 1) * stride).max(tail) + len);
    // SAFETY: `base` covers every source (asserted), `out` is exclusively borrowed for `len` bytes and written whole.
    unsafe {
        fold_strided_raw::<MAX>(base.as_ptr(), stride, count, out.as_mut_ptr(), len, tail);
        out.assume_init()
    }
}

/// [`fold_strided_tail_into`] without the extra slice, for a buffer that has been written already.
///
/// # Panics
///
/// As [`fold_strided_tail_into`].
#[inline(always)]
pub(in super::super) fn fold_strided<const MAX: bool>(
    base: &[u8],
    stride: usize,
    count: usize,
    out: &mut [u8],
) {
    assert!(count > 0 && base.len() >= (count - 1) * stride + out.len());
    // SAFETY: as in `fold_strided_tail_into`.
    unsafe {
        fold_strided_raw::<MAX>(
            base.as_ptr(),
            stride,
            count,
            out.as_mut_ptr(),
            out.len(),
            NO_TAIL,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;

    /// Bytes that differ between the sources and between neighbours.
    fn source(seed: usize, len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| ((i * 37 + seed * 101) % 251) as u8)
            .collect()
    }

    #[rstest]
    fn equals_the_byte_by_byte_extreme(#[values(0, 1, 15, 16, 17, 31, 32, 33, 100)] len: usize) {
        let sources = [source(1, len), source(2, len + 3), source(3, len)];
        let srcs: [&[u8]; 3] = std::array::from_fn(|k| &sources[k][..]);
        let (mut low, mut high) = (vec![0; len], vec![0; len]);
        fold::<false, 3>(srcs, &mut low);
        fold::<true, 3>(srcs, &mut high);
        for i in 0..len {
            let at = srcs.map(|s| s[i]);
            assert_eq!(Some(low[i]), at.into_iter().min());
            assert_eq!(Some(high[i]), at.into_iter().max());
        }
    }

    /// Two sources take four vectors a turn: lengths around one vector, one turn and two, and what is left after them.
    #[rstest]
    fn two_sources_equal_the_byte_by_byte_extreme(
        #[values(0, 1, 15, 16, 17, 63, 64, 65, 79, 80, 81, 127, 128, 129, 200)] len: usize,
    ) {
        let (a, b) = (source(1, len), source(2, len + 3));
        // One byte more than the fold may write.
        let (mut low, mut high) = (vec![7; len + 1], vec![7; len + 1]);
        fold::<false, 2>([&a, &b], &mut low[..len]);
        fold::<true, 2>([&a, &b], &mut high[..len]);
        let expected = |pick: fn(u8, u8) -> u8| -> Vec<u8> {
            let bytes = a.iter().zip(&b).map(|(a, b)| pick(*a, *b));
            bytes.chain([7]).collect()
        };
        assert_eq!(low, expected(u8::min));
        assert_eq!(high, expected(u8::max));
    }

    #[rstest]
    fn the_strided_fold_equals_the_const_one(
        #[values(0, 1, 15, 16, 127, 128, 129, 300)] len: usize,
        #[values(1, 7, 400)] stride: usize,
    ) {
        let base = source(5, 9 * stride + len + 3);
        let fixed: [&[u8]; 9] = std::array::from_fn(|k| &base[k * stride..]);
        for max in [false, true] {
            let (mut a, mut b) = (vec![0; len], vec![0; len]);
            if max {
                fold::<true, 9>(fixed, &mut a);
                fold_strided::<true>(&base, stride, 9, &mut b);
            } else {
                fold::<false, 9>(fixed, &mut a);
                fold_strided::<false>(&base, stride, 9, &mut b);
            }
            assert_eq!(a, b);
        }
    }

    #[rstest]
    fn the_extra_source_joins_the_strided_fold(#[values(5, 16, 130)] len: usize) {
        let base = source(9, 3 * 7 + 5 + len);
        let (mut a, mut b) = (vec![0; len], vec![0; len]);
        let fixed: [&[u8]; 4] = [&base[..], &base[7..], &base[14..], &base[19..]];
        fold::<false, 4>(fixed, &mut a);
        // SAFETY: `b` is exclusively borrowed and `base` covers the sources.
        let out = unsafe { OutBuf::from_raw_parts_mut(b.as_mut_ptr(), len) };
        fold_strided_tail_into::<false>(&base, 7, 3, 19, out);
        assert_eq!(a, b);
    }

    #[rstest]
    fn a_pair_equals_two_folds(#[values(5, 16, 127, 128, 130, 300)] len: usize) {
        let base = source(3, 5 * 400 + len);
        let shared: [&[u8]; 3] = std::array::from_fn(|k| &base[k * 400..]);
        let ends = [&base[1200..], &base[1600..]];
        let (mut a, mut b) = (vec![0; len], vec![0; len]);
        fold_pair::<true>(&base, 400, 3, ends, [&mut a, &mut b]);
        for (end, got) in ends.into_iter().zip([a, b]) {
            let mut expected = vec![0; len];
            fold::<true, 4>([shared[0], shared[1], shared[2], end], &mut expected);
            assert_eq!(got, expected);
        }
    }

    #[test]
    #[should_panic(expected = "assertion failed")]
    fn a_short_source_is_refused() {
        fold::<false, 2>([&[1; 20], &[1; 19]], &mut [0; 20]);
    }
}
