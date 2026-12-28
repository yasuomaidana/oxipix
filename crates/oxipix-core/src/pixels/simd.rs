//! Planes that are filled without being zeroed first, by the threads that take their bands, and the loops of
//! [`super`] compiled for AVX2, chosen at run time.

#![deny(unsafe_op_in_unsafe_fn)]

use super::Rgba;
use crate::rows::{PARALLEL_MIN_ELEMENTS, for_each_shared_band};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, Ordering};

/// Pixels in a job: a multiple of every vector length, so that only the last job has a tail.
const JOB: usize = 1 << 13;

/// `N` planes with one byte per pixel, filled by `convert(pixels, planes)` on parts of the picture.
///
/// # Safety
///
/// `convert` must write every byte of the planes it gets, which are as long as its pixels.
pub(crate) unsafe fn planes_from<const N: usize>(
    pixels: &[Rgba],
    convert: impl Fn(&[Rgba], &mut [&mut [MaybeUninit<u8>]; N]) + Sync,
) -> [Vec<u8>; N] {
    let mut planes = [(); N].map(|()| Vec::with_capacity(pixels.len()));
    let mut parts = planes
        .each_mut()
        .map(|plane| plane.spare_capacity_mut()[..pixels.len()].chunks_mut(JOB));
    let mut jobs: Vec<_> = pixels
        .chunks(JOB)
        .map(|from| {
            let to = parts.each_mut().map(|part| part.next().expect("a part"));
            (from, to)
        })
        .collect();
    let least = PARALLEL_MIN_ELEMENTS / JOB;
    let mode = super::DIAG.load(std::sync::atomic::Ordering::Relaxed);
    let run = |jobs: &mut [(&[Rgba], [&mut [MaybeUninit<u8>]; N])]| {
        for (from, to) in jobs {
            if mode >= 10 {
                for plane in to.iter_mut() {
                    zero_lines(plane.as_mut_ptr().cast(), plane.len());
                }
            }
            convert(from, to);
        }
    };
    if mode % 10 == 0 {
        for_each_shared_band(least, &mut jobs, 1, |_, jobs| run(jobs));
    } else {
        diag::share(mode % 10, least, &mut jobs, &run);
    }
    for plane in &mut planes {
        // SAFETY: the jobs cover the first `pixels.len()` bytes of the capacity, and the caller guarantees that
        // `convert` wrote every byte of each.
        unsafe { plane.set_len(pixels.len()) };
    }
    planes
}

/// Bench only: zeroes the whole 64-byte lines inside `len` bytes at `at` without reading them.
#[allow(unsafe_code)]
pub(crate) fn zero_lines(at: *mut u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        let first = (at as usize).next_multiple_of(64);
        let end = (at as usize + len) & !63;
        let mut line = first;
        while line < end {
            // SAFETY: the line lies inside the bytes the caller is about to write.
            unsafe { core::arch::asm!("dc zva, {0}", in(reg) line, options(nostack, preserves_flags)) };
            line += 64;
        }
    }
    let _ = (at, len);
}

#[allow(unsafe_code, clippy::all)]
mod diag {
    use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering};

    static GEN: AtomicUsize = AtomicUsize::new(0);
    static DONE: AtomicUsize = AtomicUsize::new(0);
    static JOB: AtomicPtr<&'static (dyn Fn() + Sync)> = AtomicPtr::new(std::ptr::null_mut());
    static HELPERS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

    fn spin_helpers() -> usize {
        *HELPERS.get_or_init(|| {
            let count = std::thread::available_parallelism().map_or(1, usize::from) - 1;
            for _ in 0..count {
                std::thread::spawn(|| {
                    let mut seen = 0;
                    loop {
                        let now = GEN.load(Ordering::Acquire);
                        if now == seen {
                            std::hint::spin_loop();
                            continue;
                        }
                        seen = now;
                        // SAFETY: the caller keeps the job alive until every helper is done.
                        let job = unsafe { &*JOB.load(Ordering::Acquire) };
                        job();
                        DONE.fetch_add(1, Ordering::Release);
                    }
                });
            }
            count
        })
    }

    fn spin_run(drain: &(dyn Fn() + Sync)) {
        let helpers = spin_helpers();
        // SAFETY: this function returns only after every helper is done with the job.
        let mut job: &'static (dyn Fn() + Sync) = unsafe { std::mem::transmute(drain) };
        DONE.store(0, Ordering::Release);
        JOB.store(&mut job, Ordering::Release);
        GEN.fetch_add(1, Ordering::Release);
        drain();
        while DONE.load(Ordering::Acquire) != helpers {
            std::hint::spin_loop();
        }
    }

    pub(super) fn share<J: Send>(mode: usize, least: usize, jobs: &mut [J], work: &(dyn Fn(&mut [J]) + Sync)) {
        let threads = if mode >= 5 { spin_helpers() + 1 } else { rayon::current_num_threads() };
        if jobs.len() < least.max(1) || threads < 2 {
            return work(jobs);
        }
        let band = match mode {
            1 | 4 | 5 => jobs.len().div_ceil(threads * 8),
            _ => 8,
        };
        let cap = match mode {
            1 | 2 => 500,
            3 => 100,
            _ => 0,
        };
        let bands = std::sync::Mutex::new(jobs.chunks_mut(band));
        let drain = || {
            loop {
                let next = bands.lock().expect("no band panics").next();
                match next {
                    Some(band) => work(band),
                    None => break,
                }
            }
        };
        if mode >= 5 {
            return spin_run(&drain);
        }
        let active = AtomicUsize::new(0);
        rayon::in_place_scope(|scope| {
            for _ in 1..threads {
                scope.spawn(|_| {
                    active.fetch_add(1, Ordering::AcqRel);
                    drain();
                    active.fetch_sub(1, Ordering::AcqRel);
                });
            }
            drain();
            let begin = std::time::Instant::now();
            while active.load(Ordering::Acquire) != 0 && begin.elapsed().as_micros() < cap {
                std::hint::spin_loop();
            }
        });
    }
}


/// [`super::split_with_rest`].
pub(super) fn split<const N: usize>(pixels: &[Rgba]) -> ([Vec<u8>; N], Option<Rgba>) {
    let like = pixels.first().copied().unwrap_or_default();
    let varies = AtomicBool::new(false);
    let convert = |from: &[Rgba], to: &mut [&mut [MaybeUninit<u8>]; N]| {
        if !split_part(from, to, like) {
            varies.store(true, Ordering::Relaxed);
        }
    };
    // SAFETY: `split_part` writes a byte of every plane for each pixel it gets, with and without AVX2.
    let planes = unsafe { planes_from(pixels, convert) };
    (planes, (!varies.into_inner()).then_some(like))
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) use super::merge_part;
#[cfg(not(target_arch = "x86_64"))]
use super::split_part;
#[cfg(target_arch = "x86_64")]
pub(super) use x86::merge_part;
#[cfg(target_arch = "x86_64")]
use x86::split_part;

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::super::Rgba;
    use std::mem::MaybeUninit;

    /// The function `$name` of [`super::super`], compiled for AVX2 where the CPU has it.
    macro_rules! with_avx2 {
        ($name:ident -> $out:ty, $($arg:ident: $type:ty),*) => {
            pub(in super::super) fn $name<const N: usize>($($arg: $type),*) -> $out {
                #[target_feature(enable = "avx2")]
                fn vector<const N: usize>($($arg: $type),*) -> $out {
                    super::super::$name($($arg),*)
                }
                // SAFETY: the AVX2 version is only chosen when the CPU reports AVX2.
                let vector: fn($($type),*) -> $out = |$($arg),*| unsafe { vector($($arg),*) };
                let avx2 = is_x86_feature_detected!("avx2");
                let run = if avx2 { vector } else { super::super::$name };
                run($($arg),*)
            }
        };
    }

    with_avx2!(split_part -> bool, pixels: &[Rgba], planes: &mut [&mut [MaybeUninit<u8>]; N], like: Rgba);
    with_avx2!(merge_part -> (), pixels: &mut [Rgba], planes: [&[u8]; N], rest: Option<Rgba>);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::noise;

    /// The loops for the baseline CPU, which a CPU with AVX2 does not run by itself; with an alpha that differs from
    /// pixel to pixel and with one that does not.
    #[test]
    fn the_plain_loops_equal_the_chosen_ones() {
        for count in (0..=130).chain([1023, 8193]) {
            for opaque in [false, true] {
                let mut bytes = noise(4, count, 5).into_raw();
                let alpha = bytes.iter_mut().skip(3).step_by(4);
                alpha.for_each(|value| *value |= if opaque { 255 } else { 0 });
                let pixels = bytes.as_chunks::<4>().0;
                let like = pixels.first().copied().unwrap_or_default();
                let varies = AtomicBool::new(false);
                let convert = |from: &[Rgba], to: &mut [&mut [MaybeUninit<u8>]; 3]| {
                    let same = super::super::split_part(from, to, like);
                    varies.fetch_or(!same, Ordering::Relaxed);
                };
                // SAFETY: `split_part` writes a byte of every plane for each pixel it gets.
                let plain: [Vec<u8>; 3] = unsafe { planes_from(pixels, convert) };
                let (chosen, rest) = split(pixels);
                assert_eq!(plain, chosen, "{count}");
                assert_eq!(rest.is_none(), varies.into_inner(), "{count}");
                // Red goes to green and so on, so that a merge that does nothing is seen.
                let planes = [&plain[1][..], &plain[2], &plain[0]];
                for rest in [rest, None] {
                    let [mut one, mut other] = [pixels.to_vec(), pixels.to_vec()];
                    super::super::merge_part(&mut one, planes, rest);
                    merge_part(&mut other, planes, rest);
                    assert_eq!(one, other, "{count}");
                }
            }
        }
    }
}
