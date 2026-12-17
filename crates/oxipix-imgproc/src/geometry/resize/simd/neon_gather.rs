//! NEON table-gather and vertical-blend row kernels for KleidiCV resize.

use super::OutBuf;
use crate::geometry::resize::kleidi::{blend_scalar, loose_block, loose_bytes};
use crate::geometry::resize::plan::{Plan, Segment, Table};
use core::arch::aarch64::*;

/// How a block looks its bytes up in a window of source bytes.
trait Window {
    /// Register tuple holding the loaded window.
    type Loaded: Copy;
    /// Loads the window of source bytes at `window`.
    ///
    /// # Safety
    ///
    /// `window` must point to as many readable bytes as the window has (16, 32 or 48).
    unsafe fn load(window: *const u8) -> Self::Loaded;
    /// Looks up the bytes of `loaded` selected by `index` (indices past the window read as zero).
    unsafe fn lookup(loaded: Self::Loaded, index: uint8x16_t) -> uint8x16_t;
    /// The left and right neighbours of a block's bytes.
    #[inline(always)]
    unsafe fn neighbours(
        loaded: Self::Loaded,
        left: uint8x16_t,
        right: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t) {
        // SAFETY: register table lookups only.
        unsafe { (Self::lookup(loaded, left), Self::lookup(loaded, right)) }
    }
}

/// A window of 32 bytes whose even bytes are the left and whose odd bytes are the right neighbours.
struct Pairs;

impl Window for Pairs {
    type Loaded = uint8x16x2_t;
    #[inline(always)]
    unsafe fn load(window: *const u8) -> Self::Loaded {
        // SAFETY: caller guarantees 32 readable bytes.
        unsafe { vld2q_u8(window) }
    }
    #[inline(always)]
    unsafe fn lookup(loaded: Self::Loaded, _index: uint8x16_t) -> uint8x16_t {
        loaded.0
    }
    #[inline(always)]
    unsafe fn neighbours(
        loaded: Self::Loaded,
        _left: uint8x16_t,
        _right: uint8x16_t,
    ) -> (uint8x16_t, uint8x16_t) {
        (loaded.0, loaded.1)
    }
}

/// A window of one, two, or three 16-byte registers.
macro_rules! impl_window {
    ($name:ident, $loaded:ty, $load:ident, $lookup:ident) => {
        struct $name;
        impl Window for $name {
            type Loaded = $loaded;
            #[inline(always)]
            unsafe fn load(window: *const u8) -> Self::Loaded {
                // SAFETY: caller guarantees readable bytes for this window size.
                unsafe { $load(window) }
            }
            #[inline(always)]
            unsafe fn lookup(loaded: Self::Loaded, index: uint8x16_t) -> uint8x16_t {
                // SAFETY: register table lookup only.
                unsafe { $lookup(loaded, index) }
            }
        }
    };
}

impl_window!(One, uint8x16_t, vld1q_u8, vqtbl1q_u8);
impl_window!(Two, uint8x16x2_t, vld1q_u8_x2, vqtbl2q_u8);
impl_window!(Three, uint8x16x3_t, vld1q_u8_x3, vqtbl3q_u8);

/// How a block's bytes are loaded and stored.
trait Store {
    /// Loads the block's leading bytes from `src` into the low lanes of a 16-byte register.
    ///
    /// # Safety
    ///
    /// `src` must be readable for the block's bytes (16 or 8).
    unsafe fn load(src: *const u8) -> uint8x16_t;
    /// Writes the leading bytes of `v` to `out`.
    ///
    /// # Safety
    ///
    /// `out` must be valid for writing the block's bytes (16 or 8).
    unsafe fn store(out: *mut u8, v: uint8x16_t);
}

/// A block of 16 bytes.
struct Sixteen;
/// A block of 8 bytes.
struct Eight;

impl Store for Sixteen {
    #[inline(always)]
    unsafe fn load(src: *const u8) -> uint8x16_t {
        // SAFETY: the caller guarantees 16 readable bytes.
        unsafe { vld1q_u8(src) }
    }
    #[inline(always)]
    unsafe fn store(out: *mut u8, v: uint8x16_t) {
        // SAFETY: the caller guarantees 16 writable bytes.
        unsafe { vst1q_u8(out, v) }
    }
}

impl Store for Eight {
    #[inline(always)]
    unsafe fn load(src: *const u8) -> uint8x16_t {
        // SAFETY: the caller guarantees 8 readable bytes.
        unsafe { vcombine_u8(vld1_u8(src), vdup_n_u8(0)) }
    }
    #[inline(always)]
    unsafe fn store(out: *mut u8, v: uint8x16_t) {
        // SAFETY: the caller guarantees 8 writable bytes.
        unsafe { vst1_u8(out, vget_low_u8(v)) }
    }
}

/// `a + (((b - a) * w + 16384) >> 15)` on 16 bytes, with the weights of the low and high 8 bytes.
#[inline(always)]
unsafe fn lerp16(a: uint8x16_t, b: uint8x16_t, w_lo: int16x8_t, w_hi: int16x8_t) -> uint8x16_t {
    const { assert!(cfg!(target_endian = "little")) };
    // SAFETY: register arithmetic only; NEON is part of the aarch64 baseline, and on little-endian
    // `vuzp1q_u8` picks the low byte of each 16-bit signed delta so wrapping byte addition equals
    // `(a + delta) as u8`.
    unsafe {
        let d_lo = vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(b), vget_low_u8(a)));
        let d_hi = vreinterpretq_s16_u16(vsubl_high_u8(b, a));
        // vqrdmulh computes (2 * x * y + 2^15) >> 16, which is (x * y + 2^14) >> 15 for these ranges.
        let r_lo = vreinterpretq_u8_s16(vqrdmulhq_s16(d_lo, w_lo));
        let r_hi = vreinterpretq_u8_s16(vqrdmulhq_s16(d_hi, w_hi));
        vaddq_u8(a, vuzp1q_u8(r_lo, r_hi))
    }
}

/// Loads left/right indices and 15-bit weights from `table`.
///
/// # Safety
///
/// Register loads from valid aligned fields of `table`.
#[inline(always)]
unsafe fn load_meta(table: &Table) -> (uint8x16_t, uint8x16_t, int16x8_t, int16x8_t) {
    // SAFETY: `left` and `right` have 16 `u8`s and `weight` has 16 `i16`s.
    unsafe {
        let weights = table.weight.as_ptr();
        (
            vld1q_u8(table.left.as_ptr()),
            vld1q_u8(table.right.as_ptr()),
            vld1q_s16(weights),
            vld1q_s16(weights.add(8)),
        )
    }
}

/// Gathers and horizontally blends one table block from `row`.
///
/// # Safety
///
/// `row.add(base as usize)` must be readable for the window size of `W`.
#[inline(always)]
unsafe fn gather_table<W: Window>(
    row: *const u8,
    base: u32,
    left: uint8x16_t,
    right: uint8x16_t,
    w_lo: int16x8_t,
    w_hi: int16x8_t,
) -> uint8x16_t {
    // SAFETY: caller guarantees readable window bytes at `row + base`.
    unsafe {
        let win = W::load(row.add(base as usize));
        let (l, r) = W::neighbours(win, left, right);
        lerp16(l, r, w_lo, w_hi)
    }
}

/// Dispatches each segment of `plan` to `$loose` or `$run::<Window, Store>`.
macro_rules! visit_segments {
    ($plan:expr, $loose:expr, $run:ident($($arg:expr),*)) => {
        for segment in &$plan.segments {
            match segment {
                Segment::Loose(block) => $loose(block),
                Segment::Tables { pairs: true, tables, .. } => $run::<Pairs, Sixteen>($($arg,)* tables),
                Segment::Tables { regs: 1, len: 16, tables, .. } => $run::<One, Sixteen>($($arg,)* tables),
                Segment::Tables { regs: 2, len: 16, tables, .. } => $run::<Two, Sixteen>($($arg,)* tables),
                Segment::Tables { regs: 3, len: 16, tables, .. } => $run::<Three, Sixteen>($($arg,)* tables),
                Segment::Tables { regs: 1, tables, .. } => $run::<One, Eight>($($arg,)* tables),
                Segment::Tables { tables, .. } => $run::<Two, Eight>($($arg,)* tables),
            }
        }
    };
}

/// Blends one loose block into `out_ptr[b.out..b.out + b.len]`.
///
/// # Safety
/// `out_ptr.add(b.out)` must be valid for non-overlapping mutable writes of `b.len` bytes.
#[cold]
#[inline(never)]
unsafe fn loose_blend(
    src0: Option<&[u8]>,
    row: &[u8],
    top: &[u8],
    b: &crate::geometry::resize::plan::Block,
    cache: &mut [u8],
    w: u16,
    out_ptr: *mut u8,
) {
    let mut stack = [0u8; 16];
    let top_bytes = if let Some(row0) = src0 {
        loose_bytes(row0, b, &mut stack[..b.len]);
        &stack[..b.len]
    } else {
        &top[b.out..b.out + b.len]
    };
    loose_block(row, b, cache);
    let r = b.out..b.out + b.len;
    // SAFETY: caller guarantees `out_ptr[b.out..b.out + b.len]` is exclusively writable.
    let sub = unsafe { OutBuf::from_raw_parts_mut(out_ptr.add(b.out), b.len) };
    let _ = blend_scalar(top_bytes, &cache[r], w, sub);
}

/// NEON [`super::gather_row`].
pub(crate) fn gather_row(row: &[u8], plan: &Plan, out: &mut [u8]) {
    // SAFETY: `simd::gather_row` verified `row`/`out` lengths against `plan`, and `Builder::lookup`
    // guarantees every segment stays inside `0..plan.src_len` and `0..plan.dst_len`.
    unsafe {
        let (rp, op) = (row.as_ptr(), out.as_mut_ptr());
        visit_segments!(plan, |b| loose_block(row, b, out), tables_gather(rp, op));
    }
}

trait BlendOp {
    /// # Safety
    /// Caller's `out_ptr` must cover `0..plan.dst_len` with disjoint per-segment regions.
    unsafe fn loose(&mut self, block: &crate::geometry::resize::plan::Block);
    /// # Safety
    /// Caller's buffers and `tables` must satisfy `plan` length guarantees for every table in `tables`.
    unsafe fn run<W: Window, S: Store>(&mut self, vw: int16x8_t, tables: &[Table]);
}

macro_rules! blend_op {
    ($name:ident, $a:ident, $b:ident, $src0:expr, $row:ident, $top:expr, $tables:ident) => {
        struct $name<'a> {
            $a: &'a [u8],
            $b: &'a [u8],
            cache: &'a mut [u8],
            out_ptr: *mut u8,
            w: u16,
        }
        impl BlendOp for $name<'_> {
            unsafe fn loose(&mut self, block: &crate::geometry::resize::plan::Block) {
                // SAFETY: caller guarantees `out_ptr` covers `block.out..block.out + block.len`.
                unsafe {
                    loose_blend(
                        $src0(self.$a),
                        self.$row,
                        $top(self.$b),
                        block,
                        self.cache,
                        self.w,
                        self.out_ptr,
                    );
                }
            }
            #[inline(always)]
            unsafe fn run<W: Window, S: Store>(&mut self, vw: int16x8_t, tables: &[Table]) {
                // SAFETY: caller verified all slices against `plan` bounds.
                unsafe {
                    $tables::<W, S>(
                        self.$a.as_ptr(),
                        self.$b.as_ptr(),
                        self.cache.as_mut_ptr(),
                        self.out_ptr,
                        vw,
                        tables,
                    );
                }
            }
        }
    };
}

blend_op!(
    GatherBlend,
    row,
    top,
    |_| None,
    row,
    |t| t,
    tables_gather_blend
);
blend_op!(
    PairBlend,
    row0,
    row1,
    Some,
    row1,
    |_| &[][..],
    tables_pair_blend
);

/// # Safety
/// Every buffer inside `op` and the output pointer must cover `plan.src_len` / `plan.dst_len`.
#[inline(always)]
unsafe fn run_blend<B: BlendOp>(plan: &Plan, w: u16, mut op: B) {
    let weight = i16::try_from(w).unwrap_or(i16::MAX);
    // SAFETY: register splats and table calls inside `op.run`, whose slices caller verified against `plan`.
    unsafe {
        let vw = vdupq_n_s16(weight);
        for segment in &plan.segments {
            match segment {
                Segment::Loose(block) => op.loose(block),
                Segment::Tables {
                    pairs: true,
                    tables,
                    ..
                } => op.run::<Pairs, Sixteen>(vw, tables),
                Segment::Tables {
                    regs: 1,
                    len: 16,
                    tables,
                    ..
                } => op.run::<One, Sixteen>(vw, tables),
                Segment::Tables {
                    regs: 2,
                    len: 16,
                    tables,
                    ..
                } => op.run::<Two, Sixteen>(vw, tables),
                Segment::Tables {
                    regs: 3,
                    len: 16,
                    tables,
                    ..
                } => op.run::<Three, Sixteen>(vw, tables),
                Segment::Tables {
                    regs: 1, tables, ..
                } => op.run::<One, Eight>(vw, tables),
                Segment::Tables { tables, .. } => op.run::<Two, Eight>(vw, tables),
            }
        }
    }
}

/// Gathers `row` horizontally into `cache` and blends with `top` into `out` in one pass.
pub(crate) fn gather_and_blend<'a>(
    row: &[u8],
    plan: &Plan,
    top: &[u8],
    cache: &mut [u8],
    w: u16,
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let out_ptr = out.as_mut_ptr();
    // SAFETY: `simd::gather_and_blend` verified lengths match `plan`, and `plan.segments` covers `0..out.len()`.
    unsafe {
        run_blend(
            plan,
            w,
            GatherBlend {
                row,
                top,
                cache,
                out_ptr,
                w,
            },
        );
        out.assume_init()
    }
}

/// Gathers `row0` and `row1` horizontally, caches `row1` into `cache1`, and blends both into `out`.
pub(crate) fn gather_pair_and_blend<'a>(
    (row0, row1): (&[u8], &[u8]),
    plan: &Plan,
    (_cache0, cache1): (&mut [u8], &mut [u8]),
    w: u16,
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let out_ptr = out.as_mut_ptr();
    // SAFETY: `simd::gather_pair_and_blend` verified lengths match `plan`, and `plan.segments` covers `0..out.len()`.
    unsafe {
        run_blend(
            plan,
            w,
            PairBlend {
                row0,
                row1,
                cache: cache1,
                out_ptr,
                w,
            },
        );
        out.assume_init()
    }
}

/// # Safety
/// `row` and `out` must be valid for all offsets referenced by `tables` and window `W`.
unsafe fn tables_gather<W: Window, S: Store>(row: *const u8, out: *mut u8, tables: &[Table]) {
    for table in tables {
        // SAFETY: caller verified `row`/`out` lengths >= `plan.src_len`/`plan.dst_len`, and
        // `Builder::lookup` guarantees `base + window <= src_len` and `out + block_len <= dst_len`.
        unsafe {
            let (left, right, w_lo, w_hi) = load_meta(table);
            let result = gather_table::<W>(row, table.base, left, right, w_lo, w_hi);
            S::store(out.add(table.out as usize), result);
        }
    }
}

/// # Safety
/// `row`, `top`, `cache`, and `out` must be valid for all offsets referenced by `tables` and window `W`.
unsafe fn tables_gather_blend<W: Window, S: Store>(
    row: *const u8,
    top: *const u8,
    cache: *mut u8,
    out: *mut u8,
    vw: int16x8_t,
    tables: &[Table],
) {
    for table in tables {
        // SAFETY: caller verified all row/cache/out slices cover `plan.src_len`/`plan.dst_len`.
        unsafe {
            let (left, right, w_lo, w_hi) = load_meta(table);
            let bot = gather_table::<W>(row, table.base, left, right, w_lo, w_hi);
            let offset = table.out as usize;
            let top_v = S::load(top.add(offset));
            S::store(cache.add(offset), bot);
            S::store(out.add(offset), lerp16(top_v, bot, vw, vw));
        }
    }
}

/// # Safety
/// `row0`, `row1`, `cache1`, and `out` must be valid for all offsets referenced by `tables` and window `W`.
unsafe fn tables_pair_blend<W: Window, S: Store>(
    row0: *const u8,
    row1: *const u8,
    cache1: *mut u8,
    out: *mut u8,
    vw: int16x8_t,
    tables: &[Table],
) {
    for table in tables {
        // SAFETY: caller verified all row/cache/out slices cover `plan.src_len`/`plan.dst_len`.
        unsafe {
            let (left, right, w_lo, w_hi) = load_meta(table);
            let top = gather_table::<W>(row0, table.base, left, right, w_lo, w_hi);
            let bot = gather_table::<W>(row1, table.base, left, right, w_lo, w_hi);
            let offset = table.out as usize;
            S::store(cache1.add(offset), bot);
            S::store(out.add(offset), lerp16(top, bot, vw, vw));
        }
    }
}

/// Two output rows at once, each the blend of a pair of gathered rows (see [`gather_pair_and_blend`]): the table
/// of a block is loaded once for four gathers. `rows` are `[top0, bottom0, top1, bottom1]`, and the second
/// bottom row is left in `cache`.
///
pub(crate) fn gather_quad_and_blend<'a>(
    rows: [&[u8]; 4],
    plan: &Plan,
    cache: &mut [u8],
    (wa, wb): (u16, u16),
    mut out: OutBuf<'a>,
) -> &'a mut [u8] {
    let op = out.as_mut_ptr();
    // SAFETY: `simd::gather_quad_and_blend` verified the lengths against `plan`, and `plan.segments` (all table
    // segments) cover `0..dst_len` of each of the two output rows.
    unsafe {
        let (first, second) = (op, op.add(plan.dst_len));
        let rows_in = rows;
        let rows = rows.map(<[u8]>::as_ptr);
        let weight = |w: u16| vdupq_n_s16(i16::try_from(w).unwrap_or(i16::MAX));
        let vw = (weight(wa), weight(wb));
        visit_segments!(
            plan,
            |b| {
                // The two rows one after the other, the second leaving its bottom row in `cache`.
                loose_blend(Some(rows_in[0]), rows_in[1], &[], b, cache, wa, first);
                loose_blend(Some(rows_in[2]), rows_in[3], &[], b, cache, wb, second);
            },
            tables_quad(rows, cache.as_mut_ptr(), (first, second), vw)
        );
        out.assume_init()
    }
}

/// # Safety
/// The rows, `cache` and the outputs must be valid for all offsets referenced by `tables` and window `W`.
unsafe fn tables_quad<W: Window, S: Store>(
    rows: [*const u8; 4],
    cache: *mut u8,
    (first, second): (*mut u8, *mut u8),
    (va, vb): (int16x8_t, int16x8_t),
    tables: &[Table],
) {
    for table in tables {
        // SAFETY: the caller verified every slice against `plan`'s lengths.
        unsafe {
            let (left, right, w_lo, w_hi) = load_meta(table);
            let gather =
                |row: *const u8| gather_table::<W>(row, table.base, left, right, w_lo, w_hi);
            let (top_a, bottom_a) = (gather(rows[0]), gather(rows[1]));
            let (top_b, bottom_b) = (gather(rows[2]), gather(rows[3]));
            let offset = table.out as usize;
            S::store(cache.add(offset), bottom_b);
            S::store(first.add(offset), lerp16(top_a, bottom_a, va, va));
            S::store(second.add(offset), lerp16(top_b, bottom_b, vb, vb));
        }
    }
}

/// NEON [`super::blend_rows`].
pub(crate) fn blend_rows<'a>(a: &[u8], b: &[u8], w: u16, mut out: OutBuf<'a>) -> &'a mut [u8] {
    let len = out.len();
    assert!(a.len() >= len && b.len() >= len);
    if len < 16 {
        return blend_scalar(&a[..len], &b[..len], w, out);
    }
    let weight = i16::try_from(w).unwrap_or(i16::MAX);
    let vector_len = len / 16 * 16;
    let op = out.as_mut_ptr();
    // SAFETY: `a`, `b`, and `out` have at least `len >= 16` bytes; every 16-byte step and the final
    // overlapping 16-byte tail at `len - 16` cover all of `0..len`.
    unsafe {
        let vw = vdupq_n_s16(weight);
        for offset in (0..vector_len).step_by(16) {
            let v = lerp16(
                vld1q_u8(a.as_ptr().add(offset)),
                vld1q_u8(b.as_ptr().add(offset)),
                vw,
                vw,
            );
            vst1q_u8(op.add(offset), v);
        }
        if vector_len < len {
            let tail = len - 16;
            let v = lerp16(
                vld1q_u8(a.as_ptr().add(tail)),
                vld1q_u8(b.as_ptr().add(tail)),
                vw,
                vw,
            );
            vst1q_u8(op.add(tail), v);
        }
        out.assume_init()
    }
}
