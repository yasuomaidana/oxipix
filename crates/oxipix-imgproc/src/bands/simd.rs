//! Spinning-then-parking worker pool for macOS/Apple row bands.

use std::any::Any;
use std::cell::Cell;
use std::mem::MaybeUninit;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

#[repr(align(64))]
struct CachePadded(AtomicUsize);

#[derive(Clone, Copy)]
struct BandLayout {
    out_ptr: *mut u8,
    out_len: usize,
    per_band_bytes: usize,
    per_band_rows: usize,
    count: usize,
}

type BandWork<'a> = &'a (dyn Fn(usize, *mut u8, usize) + Sync);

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

struct Pool {
    pool_lock: Mutex<()>,
    epoch: CachePadded,
    park_lock: Mutex<usize>,
    park_cv: Condvar,
    sleepers: AtomicUsize,
    job: Job,
}

thread_local! {
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

static POOL: OnceLock<&'static Pool> = OnceLock::new();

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

fn spin_while(mut cond: impl FnMut() -> bool) {
    while cond() {
        std::hint::spin_loop();
    }
}

fn run_inline(layout: BandLayout, work: BandWork<'_>) {
    for idx in 0..layout.count {
        let start = idx * layout.per_band_bytes;
        let len = (layout.out_len - start).min(layout.per_band_bytes);
        // SAFETY: the caller grants exclusive access to `out_ptr[..out_len]`, disjoint per band.
        unsafe { work(idx * layout.per_band_rows, layout.out_ptr.add(start), len) };
    }
}

impl Pool {
    fn work_bands(&self, layout: BandLayout, work: BandWork<'_>) {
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
                        // SAFETY: `work_ptr` points to the stack local `&dyn Fn(...)` of `Pool::run`, valid
                        // until `workers_in_flight` drops to zero.
                        let work = unsafe {
                            *self
                                .job
                                .work_ptr
                                .load(Ordering::Acquire)
                                .cast::<BandWork<'_>>()
                        };
                        self.work_bands(layout, work);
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

    fn run(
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
            return run_inline(layout, work);
        }
        let pool = get_pool();
        let Ok(_guard) = pool.pool_lock.try_lock() else {
            return run_inline(layout, work);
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
        pool.work_bands(layout, work);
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

pub(super) fn apply_bands(
    out: &mut [MaybeUninit<u8>],
    row_len: usize,
    per_band_rows: usize,
    work: &(dyn Fn(usize, &mut [MaybeUninit<u8>]) + Sync),
) {
    let adapter = |first: usize, ptr: *mut u8, len: usize| {
        // SAFETY: `Pool::run` passes a disjoint mutable byte subslice for each band.
        let band = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<MaybeUninit<u8>>(), len) };
        work(first, band);
    };
    Pool::run(
        out.as_mut_ptr().cast(),
        out.len(),
        per_band_rows * row_len,
        per_band_rows,
        &adapter,
    );
}

#[cfg(test)]
pub(super) fn write_bytes(out: &mut [u8], fill: impl FnOnce(&mut [MaybeUninit<u8>])) {
    // SAFETY: `MaybeUninit<u8>` has identical layout to `u8`, `out` is already initialised, and tests only
    // write initialised bytes into the slice.
    let buf = unsafe {
        std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u8>>(), out.len())
    };
    fill(buf);
}
