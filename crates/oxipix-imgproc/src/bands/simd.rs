#![deny(unsafe_op_in_unsafe_fn)]

#[cfg(feature = "parallel")]
use crate::rows::PARALLEL_MIN_ELEMENTS;
use std::mem::MaybeUninit;
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
use std::sync::{Condvar, Mutex, OnceLock, PoisonError, TryLockError};
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
use std::{any::Any, cell::Cell, time::Duration, time::Instant};

fn check_slice(slice: &mut [MaybeUninit<u8>], fill: impl FnOnce(OutBuf<'_>) -> &mut [u8]) {
    let (ptr, len) = (slice.as_ptr().cast::<u8>(), slice.len());
    let done = fill(OutBuf(slice));
    assert_eq!(done.len(), len);
    assert_eq!(done.as_ptr(), ptr);
}

/// Writes `bytes` to `slots`, which are as many.
#[inline(always)]
fn write_group<const N: usize>(slots: &mut [MaybeUninit<u8>], bytes: [u8; N]) {
    for (slot, byte) in slots.iter_mut().zip(bytes) {
        slot.write(byte);
    }
}

/// Lines of one length that a kernel loads neighbouring columns from, without a bounds check per load.
#[derive(Clone, Copy)]
pub(crate) struct Lines<'a, const LINES: usize> {
    lines: [&'a [u8]; LINES],
    len: usize,
}

impl<'a, const LINES: usize> Lines<'a, LINES> {
    pub(crate) fn new(lines: [&'a [u8]; LINES]) -> Self {
        let len = lines.first().map_or(0, |line| line.len());
        assert!(lines.iter().all(|line| line.len() == len));
        Self { lines, len }
    }

    /// The `N`-byte loads that start at most `reach` bytes right of `start`. This is the one check for all of them.
    #[inline(always)]
    pub(crate) fn group<const N: usize>(self, start: usize, reach: usize) -> Group<'a, N, LINES> {
        let last = self
            .len
            .checked_sub(N)
            .and_then(|end| end.checked_sub(reach));
        assert!(last.is_some_and(|last| start <= last));
        Group {
            lines: self.lines,
            start,
            reach,
        }
    }
}

/// The loads of one lane group, made by [`Lines::group`] alone: every line has `start + reach + N` bytes or more.
#[derive(Clone, Copy)]
pub(crate) struct Group<'a, const N: usize, const LINES: usize> {
    lines: [&'a [u8]; LINES],
    start: usize,
    reach: usize,
}

impl<const N: usize, const LINES: usize> Group<'_, N, LINES> {
    /// The `N` bytes of `line` that lie `offset <= reach` bytes right of the group's start.
    #[inline(always)]
    pub(crate) fn load(&self, line: usize, offset: usize) -> [u8; N] {
        assert!(offset <= self.reach);
        let line = self.lines[line];
        // SAFETY: `start + offset + N <= start + reach + N <= line.len()`, by the check in `Lines::group` and the
        // assertion above.
        unsafe {
            line.as_ptr()
                .add(self.start + offset)
                .cast::<[u8; N]>()
                .read_unaligned()
        }
    }
}

/// Writes the groups that begin `start` bytes into the upper row and, where there is one, into the lower row.
#[inline(always)]
fn write_pair<const N: usize>(
    upper: &mut [MaybeUninit<u8>],
    lower: &mut [MaybeUninit<u8>],
    start: usize,
    [above, below]: [[u8; N]; 2],
) {
    write_group(&mut upper[start..][..N], above);
    if !lower.is_empty() {
        write_group(&mut lower[start..][..N], below);
    }
}

/// Write-only destination buffer backed by potentially uninitialised bytes.
///
/// The inner slice is private so safe callers can only turn it into `&mut [u8]`
/// by filling rows/chunks through checked methods or by letting `simd/` modules
/// hand over a verified SIMD-written prefix and scalar tail.
pub(crate) struct OutBuf<'a>(&'a mut [MaybeUninit<u8>]);

mod pairs;
#[cfg(all(
    feature = "parallel",
    not(all(feature = "apple-pool", target_vendor = "apple"))
))]
mod spread;

impl<'a> OutBuf<'a> {
    /// Creates an [`OutBuf`] over `ptr[..len]`.
    ///
    /// # Safety
    /// `ptr` must be valid for non-overlapping mutable writes of `len` bytes for `'a`.
    pub(crate) unsafe fn from_raw_parts_mut(ptr: *mut u8, len: usize) -> Self {
        // SAFETY: the caller guarantees `ptr[..len]` is exclusively borrowed and writable for `'a`.
        Self(unsafe { std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), len) })
    }

    pub(crate) fn len(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn as_mut_ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast()
    }

    /// Marks the buffer as completely initialised.
    ///
    /// # Safety
    /// Every byte of `self` must already have been initialised.
    pub(crate) unsafe fn assume_init(self) -> &'a mut [u8] {
        // SAFETY: `MaybeUninit<u8>` has identical layout to `u8` and the caller guarantees all
        // `self.0.len()` bytes are initialised.
        unsafe { std::slice::from_raw_parts_mut(self.0.as_mut_ptr().cast::<u8>(), self.0.len()) }
    }

    /// Accepts `written` already-initialised leading bytes, fills any remaining bytes via `tail`,
    /// verifies `tail` wrote its exact slice, and returns the complete initialised buffer.
    ///
    /// # Safety
    /// `written <= self.len()` and the first `written` bytes of `self` must already be initialised.
    pub(crate) unsafe fn assume_prefix_and_fill_tail(
        self,
        written: usize,
        tail: impl FnOnce(OutBuf<'_>) -> &mut [u8],
    ) -> &'a mut [u8] {
        assert!(written <= self.0.len());
        if written < self.0.len() {
            check_slice(&mut self.0[written..], tail);
        }
        // SAFETY: `0..written` is guaranteed initialised and `written..` was filled by `tail`.
        unsafe { self.assume_init() }
    }

    /// Fills the buffer on bands of a few rows of `row_len` bytes ([`fine_bands`]): each
    /// band is zeroed by the thread that takes it and then handed to `work` with the number of its first row.
    pub(crate) fn zeroed_fine_bands(
        self,
        row_len: usize,
        work: &(dyn Fn(usize, &mut [u8]) + Sync),
    ) -> &'a mut [u8] {
        fine_bands(&mut *self.0, row_len, &|first, band| {
            band.fill(MaybeUninit::new(0));
            // SAFETY: every byte of `band` has just been written.
            work(first, unsafe { OutBuf(band).assume_init() });
        });
        // SAFETY: `fine_bands` hands every element to one band, and each band was zeroed above.
        unsafe { self.assume_init() }
    }

    /// Writes one row of `row_len` bytes, or two, `N` bytes at a time: `group(start)` gives the bytes from
    /// `start` of the first and of the second row. The last group of a row overlaps the one before it.
    #[inline(always)]
    pub(crate) fn write_groups<const N: usize>(
        self,
        row_len: usize,
        group: impl FnMut(usize) -> [[u8; N]; 2],
    ) -> &'a mut [u8] {
        self.write_split(row_len, 1, group)
    }

    /// [`OutBuf::write_groups`] for a kernel with a faster way through the inside of a row: the groups that start
    /// at least `N` bytes into the row and end at least `reach` bytes before its end come from `inside`, which may
    /// therefore read that far around them, and the others from `group`. They are two closures so that the loop
    /// over the inside of a row has no choice to make.
    pub(crate) fn write_groups_inside<const N: usize>(
        self,
        row_len: usize,
        reach: usize,
        mut inside: impl FnMut(usize) -> [[u8; N]; 2],
        group: impl FnMut(usize) -> [[u8; N]; 2],
    ) -> &'a mut [u8] {
        let after_inside = (row_len.saturating_sub(reach) / N.max(1)).max(1);
        let (upper, lower) = self.0.split_at_mut(row_len);
        for i in 1..after_inside {
            write_pair(upper, lower, i * N, inside(i * N));
        }
        self.write_split(row_len, after_inside, group)
    }

    /// Writes the first group of the rows and those from number `after_inside` on, then hands the rows over: the
    /// groups in between are already written.
    #[inline(always)]
    fn write_split<const N: usize>(
        self,
        row_len: usize,
        after_inside: usize,
        mut group: impl FnMut(usize) -> [[u8; N]; 2],
    ) -> &'a mut [u8] {
        assert!(row_len >= N && (self.0.len() == row_len || self.0.len() == 2 * row_len));
        let (upper, lower) = self.0.split_at_mut(row_len);
        let groups = row_len.div_ceil(N);
        let after_inside = after_inside.min(groups);
        // One place where `group` is called, so that it is inlined there.
        for i in 0..=groups - after_inside {
            let index = if i == 0 { 0 } else { after_inside + i - 1 };
            let start = (index * N).min(row_len - N);
            write_pair(upper, lower, start, group(start));
        }
        // SAFETY: the groups cover `0..row_len`, so every byte of the one or two rows was written.
        unsafe { self.assume_init() }
    }

    /// Writes the buffer one `row_len`-byte chunk at a time, verifying every row's returned slice.
    pub(crate) fn write_rows(
        self,
        row_len: usize,
        mut write: impl FnMut(usize, OutBuf<'_>) -> &mut [u8],
    ) -> &'a mut [u8] {
        for (y, row) in self.0.chunks_mut(row_len).enumerate() {
            check_slice(row, |buf| write(y, buf));
        }
        // SAFETY: every chunk of `self.0` was passed to `write` and verified in pointer and length.
        unsafe { self.assume_init() }
    }

    /// Zeroes the buffer, then lets `write` fill it as a plain slice (the zeroes stay where `write` leaves them).
    pub(crate) fn fill_zeroed(self, write: impl FnOnce(&mut [u8])) -> &'a mut [u8] {
        for slot in &mut *self.0 {
            slot.write(0);
        }
        // SAFETY: the loop above initialised every byte.
        let done = unsafe { self.assume_init() };
        write(done);
        done
    }

    /// Writes `combine(first[i], second[i])` to every byte `i`. Both inputs are as long as the buffer.
    pub(crate) fn zip_from<T: Copy>(
        self,
        first: &[T],
        second: &[T],
        combine: impl Fn(T, T) -> u8,
    ) -> &'a mut [u8] {
        assert_eq!((first.len(), second.len()), (self.0.len(), self.0.len()));
        for ((slot, &a), &b) in self.0.iter_mut().zip(first).zip(second) {
            slot.write(combine(a, b));
        }
        // SAFETY: both inputs are as long as the buffer, so the loop wrote every byte.
        unsafe { self.assume_init() }
    }

    /// Fills the buffer one `C`-byte chunk at a time via `write`, returning the initialised slice.
    pub(crate) fn fill_chunks<const C: usize>(
        self,
        mut write: impl FnMut(usize, &mut [u8; C]),
    ) -> &'a mut [u8] {
        let (chunks, rem) = self.0.as_chunks_mut::<C>();
        assert!(rem.is_empty());
        let mut tmp = [0u8; C];
        for (i, dst) in chunks.iter_mut().enumerate() {
            write(i, &mut tmp);
            for (slot, &val) in dst.iter_mut().zip(tmp.iter()) {
                slot.write(val);
            }
        }
        // SAFETY: `rem` is empty and every element of every chunk was written via `MaybeUninit::write`.
        unsafe { self.assume_init() }
    }
}

/// Allocates `len` bytes without zeroing, fills them via `fill`, and returns the initialised `Vec`.
pub(crate) fn filled(len: usize, fill: impl FnOnce(OutBuf<'_>) -> &mut [u8]) -> Vec<u8> {
    let mut out = Vec::new();
    extend_filled(&mut out, len, fill);
    out
}

/// Appends `len` bytes to `out` without zeroing them first, filled via `fill`.
pub(crate) fn extend_filled(
    out: &mut Vec<u8>,
    len: usize,
    fill: impl FnOnce(OutBuf<'_>) -> &mut [u8],
) {
    let old = out.len();
    out.reserve_exact(len);
    let spare = out.spare_capacity_mut()[..len].as_mut_ptr().cast::<u8>();
    // SAFETY: `spare` points at `len` bytes of capacity that `out` owns and nothing else borrows.
    let done = fill(unsafe { OutBuf::from_raw_parts_mut(spare, len) });
    assert_eq!(done.len(), len);
    assert_eq!(done.as_ptr(), spare.cast_const());
    // SAFETY: `done` proves the `len` bytes after `old` were initialised.
    unsafe { out.set_len(old + len) };
}

/// `len` cells filled by `work(first_row, band)` on bands of whole rows of `row_len` cells, on the rayon pool of
/// [`crate::rows`]. Each cell is zero when `work` gets it.
///
/// One thread gets the rows of a large output at once, in memory that is zero from the start: the system hands out large
/// blocks cleared, so clearing the bands would be a second pass over all of it.
pub(crate) fn filled_cells<F>(len: usize, row_len: usize, work: F) -> Vec<u32>
where
    F: Fn(usize, &mut [u32]) + Sync,
{
    // The number of threads is only asked for a large output, because the question starts the global pool.
    #[cfg(feature = "parallel")]
    if len < PARALLEL_MIN_ELEMENTS || rayon::current_num_threads() > 1 {
        return shared_cells(len, row_len, work);
    }
    let _ = row_len;
    let mut out = vec![0; len];
    work(0, &mut out);
    out
}

/// [`filled_cells`] on bands, each cleared by the thread that takes it, just before `work` gets it.
#[cfg(feature = "parallel")]
fn shared_cells<F>(len: usize, row_len: usize, work: F) -> Vec<u32>
where
    F: Fn(usize, &mut [u32]) + Sync,
{
    let mut out = Vec::with_capacity(len);
    let spare = &mut out.spare_capacity_mut()[..len];
    crate::rows::for_each_shared_band(PARALLEL_MIN_ELEMENTS, spare, row_len, |first, band| {
        band.fill(MaybeUninit::new(0));
        // SAFETY: every cell of `band` has just been written, and `MaybeUninit<u32>` has the layout of `u32`.
        let band = unsafe { std::slice::from_raw_parts_mut(band.as_mut_ptr().cast(), band.len()) };
        work(first, band);
    });
    // SAFETY: the bands of `for_each_shared_band` cover all `len` cells, and each one was cleared above.
    unsafe { out.set_len(len) };
    out
}

/// Rows in each band of [`fine_bands`] on the Apple pool.
#[cfg(all(
    feature = "apple-pool",
    feature = "parallel",
    target_vendor = "apple",
    not(test)
))]
const POOL_ROWS: usize = 8;

/// [`crate::rows::for_each_fine_band`] for the warps, whose calls can be a tenth of a millisecond. On Apple
/// targets with `parallel` and `apple-pool`, a caller outside a rayon pool uses the spinning-then-parking pool
/// instead: its threads are still awake from the previous call, where rayon's have to be woken. A thread of a
/// rayon pool stays on that pool, which bounds the threads it asked for. As for the other kernels, unit tests stay
/// on rayon.
pub(crate) fn fine_bands<T: Send>(
    out: &mut [T],
    row_len: usize,
    work: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    #[cfg(all(
        feature = "apple-pool",
        feature = "parallel",
        target_vendor = "apple",
        not(test)
    ))]
    if row_len > 0 && out.len() >= PARALLEL_MIN_ELEMENTS && !crate::rows::on_pool_thread() {
        const { assert!(size_of::<T>() == 1) };
        let adapter = |first: usize, ptr: *mut u8, len: usize| {
            // SAFETY: `Pool::run` passes disjoint parts of `out`, which stays mutably borrowed until it
            // returns, and `T` is one byte wide.
            work(first, unsafe {
                std::slice::from_raw_parts_mut(ptr.cast::<T>(), len)
            });
        };
        let (ptr, len) = (out.as_mut_ptr().cast::<u8>(), out.len());
        // SAFETY: `ptr[..len]` is `out`, exclusively borrowed.
        unsafe { Pool::run(ptr, len, POOL_ROWS * row_len, POOL_ROWS, &adapter) };
        return;
    }
    crate::rows::for_each_fine_band(out, row_len, work);
}

/// [`super::for_each_band`] for a picture that is already initialised: calls `work(first_row, band)` on bands of
/// whole rows of `data`, so that a second pass over a picture goes to the same threads as the pass that made it.
pub(crate) fn for_each_band_in_place<F>(threshold: usize, data: &mut [u8], row_len: usize, work: F)
where
    F: Fn(usize, &mut [u8]) + Sync,
{
    let len = data.len();
    // SAFETY: `data` is exclusively borrowed for the call and valid for writes of `len` bytes.
    let out = unsafe { OutBuf::from_raw_parts_mut(data.as_mut_ptr(), len) };
    super::for_each_band(threshold, out, row_len, |first, band| {
        // SAFETY: every byte of `band` was initialised before it was handed out, and `work` only overwrites them.
        let rows = unsafe { band.assume_init() };
        work(first, rows);
        rows
    });
}

/// [`super::for_each_band_within_limit`] for rows of `row_cells` 32-bit cells that are already initialised: calls
/// `work(first_row, band)` on bands of whole rows of `cells`.
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
pub(crate) fn for_each_cell_band<F>(threshold: usize, cells: &mut [u32], row_cells: usize, work: F)
where
    F: Fn(usize, &mut [u32]) + Sync,
{
    let len = std::mem::size_of_val(cells);
    // SAFETY: `cells` is exclusively borrowed for the call and `len` bytes long.
    let out = unsafe { OutBuf::from_raw_parts_mut(cells.as_mut_ptr().cast(), len) };
    super::for_each_band_within_limit(threshold, out, row_cells * 4, |first, band| {
        // SAFETY: every byte of `cells` was initialised before, and `work` only overwrites them.
        let bytes = unsafe { band.assume_init() };
        // SAFETY: every bit pattern is a valid `u32`.
        let (head, band, tail) = unsafe { bytes.align_to_mut::<u32>() };
        assert!(head.is_empty() && tail.is_empty());
        work(first, band);
        bytes
    });
}

pub(super) fn run_rows<'a>(
    out: OutBuf<'a>,
    threshold: usize,
    row_len: usize,
    work: &(dyn for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync),
) -> &'a mut [u8] {
    let adapter = |first: usize, band: &mut [MaybeUninit<u8>]| {
        check_slice(band, |buf| work(first, buf));
    };
    // The same threshold in tests and in production; tests force it through `with_min_elements`.
    crate::rows::for_each_shared_band(threshold, &mut *out.0, row_len, adapter);
    // SAFETY: `for_each_shared_band` executed `adapter` across all rows and verified every band's slice.
    unsafe { out.assume_init() }
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
#[repr(align(64))]
struct CachePadded(AtomicUsize);

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
#[derive(Clone, Copy)]
struct BandLayout {
    out_ptr: *mut u8,
    out_len: usize,
    per_band_bytes: usize,
    per_band_rows: usize,
    count: usize,
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
type BandWork<'a> = &'a (dyn Fn(usize, *mut u8, usize) + Sync);

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
struct Job {
    active: AtomicBool,
    out_ptr: AtomicPtr<u8>,
    out_len: AtomicUsize,
    per_band_bytes: AtomicUsize,
    per_band_rows: AtomicUsize,
    count: AtomicUsize,
    work_ptr: AtomicPtr<()>,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    workers_in_flight: CachePadded,
    next: CachePadded,
    done: CachePadded,
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
impl Job {
    const fn new() -> Self {
        Self {
            active: AtomicBool::new(false),
            out_ptr: AtomicPtr::new(std::ptr::null_mut()),
            out_len: AtomicUsize::new(0),
            per_band_bytes: AtomicUsize::new(0),
            per_band_rows: AtomicUsize::new(0),
            count: AtomicUsize::new(0),
            work_ptr: AtomicPtr::new(std::ptr::null_mut()),
            panic: Mutex::new(None),
            workers_in_flight: CachePadded(AtomicUsize::new(0)),
            next: CachePadded(AtomicUsize::new(0)),
            done: CachePadded(AtomicUsize::new(0)),
        }
    }
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
struct Pool {
    pool_lock: Mutex<()>,
    epoch: CachePadded,
    park_lock: Mutex<usize>,
    park_cv: Condvar,
    sleepers: AtomicUsize,
    job: Job,
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
static POOL: OnceLock<&'static Pool> = OnceLock::new();

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
fn get_pool() -> &'static Pool {
    POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism().map_or(1, usize::from);
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            pool_lock: Mutex::new(()),
            epoch: CachePadded(AtomicUsize::new(0)),
            park_lock: Mutex::new(0),
            park_cv: Condvar::new(),
            sleepers: AtomicUsize::new(0),
            job: Job::new(),
        }));
        for _ in 1..threads {
            std::thread::Builder::new()
                .name("oxipix-worker".into())
                .spawn(move || pool.worker_loop())
                .expect("spawn worker thread");
        }
        pool
    })
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
fn spin_while(mut cond: impl FnMut() -> bool) {
    while cond() {
        std::hint::spin_loop();
    }
}

/// # Safety
/// `layout.out_ptr[..layout.out_len]` must be exclusively valid for disjoint band writes.
#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
unsafe fn run_inline(layout: BandLayout, work: BandWork<'_>) {
    for idx in 0..layout.count {
        let start = idx * layout.per_band_bytes;
        let len = (layout.out_len - start).min(layout.per_band_bytes);
        // SAFETY: the caller grants exclusive access to `out_ptr[..out_len]`, disjoint per band.
        unsafe { work(idx * layout.per_band_rows, layout.out_ptr.add(start), len) };
    }
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
impl Pool {
    /// # Safety
    /// `layout.out_ptr[..layout.out_len]` and `work` must stay valid until every thread in
    /// `work_bands` returns.
    unsafe fn work_bands(&self, layout: BandLayout, work: BandWork<'_>) {
        IN_POOL.set(true);
        let mut panicked: Option<Box<dyn Any + Send>> = None;
        let mut completed = 0usize;
        loop {
            let idx = self.job.next.0.fetch_add(1, Ordering::Relaxed);
            if idx >= layout.count {
                break;
            }
            let start = idx * layout.per_band_bytes;
            let len = (layout.out_len - start).min(layout.per_band_bytes);
            // SAFETY: `work_ptr` and `out_ptr` stay valid until `workers_in_flight` returns to zero.
            let res = catch_unwind(AssertUnwindSafe(|| unsafe {
                work(idx * layout.per_band_rows, layout.out_ptr.add(start), len);
            }));
            if let Err(payload) = res {
                panicked.get_or_insert(payload);
            }
            completed += 1;
        }
        if completed > 0 {
            self.job.done.0.fetch_add(completed, Ordering::Release);
        }
        IN_POOL.set(false);
        if let Some(payload) = panicked {
            self.job
                .panic
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(payload);
        }
    }

    fn park(&self, seen: usize) {
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        let mut g = self
            .park_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while self.epoch.0.load(Ordering::SeqCst) == seen {
            g = self.park_cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        self.sleepers.fetch_sub(1, Ordering::Relaxed);
    }

    fn worker_loop(&self) {
        let mut seen = 0usize;
        loop {
            let mut spins = 0u32;
            let start = Instant::now();
            loop {
                let ep = self.epoch.0.load(Ordering::Acquire);
                if ep != seen {
                    seen = ep;
                    self.job.workers_in_flight.0.fetch_add(1, Ordering::SeqCst);
                    if self.job.active.load(Ordering::SeqCst) {
                        let layout = BandLayout {
                            out_ptr: self.job.out_ptr.load(Ordering::Acquire),
                            out_len: self.job.out_len.load(Ordering::Acquire),
                            per_band_bytes: self.job.per_band_bytes.load(Ordering::Acquire),
                            per_band_rows: self.job.per_band_rows.load(Ordering::Acquire),
                            count: self.job.count.load(Ordering::Acquire),
                        };
                        // SAFETY: `work_ptr` points to the stack local `&dyn Fn(...)` of `Pool::run`,
                        // valid until `workers_in_flight` drops to zero.
                        let work = unsafe {
                            *self
                                .job
                                .work_ptr
                                .load(Ordering::Acquire)
                                .cast::<BandWork<'_>>()
                        };
                        // SAFETY: `active` is true so `Pool::run`'s `out_ptr` and `work` remain alive
                        // until after `workers_in_flight` decrements to zero below.
                        unsafe { self.work_bands(layout, work) };
                    }
                    self.job.workers_in_flight.0.fetch_sub(1, Ordering::Release);
                    break;
                }
                std::hint::spin_loop();
                spins += 1;
                if spins & 63 == 0 && start.elapsed() >= Duration::from_micros(300) {
                    self.park(seen);
                }
            }
        }
    }

    /// # Safety
    /// `out_ptr[..out_len]` must be valid for disjoint mutable writes matching `per_band_bytes`.
    unsafe fn run(
        out_ptr: *mut u8,
        out_len: usize,
        per_band_bytes: usize,
        per_band_rows: usize,
        work: BandWork<'_>,
    ) {
        let count = out_len.div_ceil(per_band_bytes);
        let layout = BandLayout {
            out_ptr,
            out_len,
            per_band_bytes,
            per_band_rows,
            count,
        };
        if IN_POOL.get() || count <= 1 {
            // SAFETY: caller grants exclusive mutable access to `out_ptr[..out_len]`.
            return unsafe { run_inline(layout, work) };
        }
        let pool = get_pool();
        let _guard = match pool.pool_lock.try_lock() {
            Ok(guard) => guard,
            Err(TryLockError::Poisoned(err)) => {
                // Recover after an earlier band panic so MT stays enabled on subsequent calls.
                pool.pool_lock.clear_poison();
                err.into_inner()
            }
            Err(TryLockError::WouldBlock) => {
                // SAFETY: caller grants exclusive mutable access to `out_ptr[..out_len]`.
                return unsafe { run_inline(layout, work) };
            }
        };
        pool.job.out_ptr.store(out_ptr, Ordering::Relaxed);
        pool.job.out_len.store(out_len, Ordering::Relaxed);
        pool.job
            .per_band_bytes
            .store(per_band_bytes, Ordering::Relaxed);
        pool.job
            .per_band_rows
            .store(per_band_rows, Ordering::Relaxed);
        pool.job.count.store(count, Ordering::Relaxed);
        pool.job.next.0.store(0, Ordering::Relaxed);
        pool.job.done.0.store(0, Ordering::Relaxed);
        pool.job
            .work_ptr
            .store((&raw const work).cast_mut().cast(), Ordering::Relaxed);
        *pool
            .job
            .panic
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = None;
        pool.job.active.store(true, Ordering::Release);
        pool.epoch.0.fetch_add(1, Ordering::SeqCst);
        if pool.sleepers.load(Ordering::SeqCst) > 0 {
            let _g = pool
                .park_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            pool.park_cv.notify_all();
        }
        // SAFETY: `layout.out_ptr` and `work` stay live on this stack frame until workers drain.
        unsafe { pool.work_bands(layout, work) };
        spin_while(|| pool.job.done.0.load(Ordering::Acquire) < count);
        pool.job.active.store(false, Ordering::SeqCst);
        spin_while(|| pool.job.workers_in_flight.0.load(Ordering::SeqCst) > 0);
        if let Some(payload) = pool
            .job
            .panic
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            resume_unwind(payload);
        }
    }
}

#[cfg(all(feature = "apple-pool", feature = "parallel", target_vendor = "apple"))]
pub(super) fn apply_bands<'a>(
    mut out: OutBuf<'a>,
    row_len: usize,
    per_band_rows: usize,
    work: &(dyn for<'b> Fn(usize, OutBuf<'b>) -> &'b mut [u8] + Sync),
) -> &'a mut [u8] {
    let adapter = |first: usize, ptr: *mut u8, len: usize| {
        // SAFETY: `Pool::run` passes a disjoint mutable byte subslice for each band.
        let done = work(first, unsafe { OutBuf::from_raw_parts_mut(ptr, len) });
        assert_eq!(done.len(), len);
        assert_eq!(done.as_ptr(), ptr);
    };
    let len = out.len();
    let ptr = out.as_mut_ptr();
    // SAFETY: `out[..len]` is exclusively borrowed and every band verifies full initialisation.
    unsafe { Pool::run(ptr, len, per_band_rows * row_len, per_band_rows, &adapter) };
    // SAFETY: `Pool::run` completed all bands without unwinding, so `out` is initialised.
    unsafe { out.assume_init() }
}
