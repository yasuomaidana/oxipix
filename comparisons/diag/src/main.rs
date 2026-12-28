//! `diag <gray|planes> <WxH> <one|all|direct> <variant>` prints the median ms of one call, sampled as the gate does.
#![allow(unsafe_op_in_unsafe_fn, clippy::missing_safety_doc)]

use core::arch::aarch64::*;
use image::RgbaImage;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

const FACTOR: i16 = 16777;

#[inline(always)]
unsafe fn eight(r: uint8x8_t, g: uint8x8_t, b: uint8x8_t) -> uint16x8_t {
    let large = vmlal_u8(vmull_u8(r, vdup_n_u8(37)), g, vdup_n_u8(73));
    let large = vmlal_u8(large, b, vdup_n_u8(14));
    let two = vaddl_u8(r, g);
    let three = vaddw_u8(two, b);
    let small = vaddq_u16(vaddq_u16(three, three), two);
    let eighths = vreinterpretq_s16_u16(vsraq_n_u16::<3>(large, small));
    vreinterpretq_u16_s16(vqrdmulhq_s16(eighths, vdupq_n_s16(FACTOR)))
}

/// Grey of `n` pixels with explicit `ld4`.
unsafe fn grey_part(px: *const u8, n: usize, out: *mut u8) {
    let mut i = 0;
    while i + 16 <= n {
        let v = vld4q_u8(px.add(4 * i));
        let low = eight(vget_low_u8(v.0), vget_low_u8(v.1), vget_low_u8(v.2));
        let high = eight(vget_high_u8(v.0), vget_high_u8(v.1), vget_high_u8(v.2));
        vst1q_u8(out.add(i), vshrn_high_n_u16::<6>(vshrn_n_u16::<6>(low), high));
        i += 16;
    }
    while i < n {
        let p = px.add(4 * i);
        *out.add(i) = oxipix_core::luma::rgb_to_luma_u8(*p, *p.add(1), *p.add(2));
        i += 1;
    }
}

unsafe fn split_part(px: *const u8, n: usize, to: [*mut u8; 3]) {
    let mut i = 0;
    while i + 16 <= n {
        let v = vld4q_u8(px.add(4 * i));
        vst1q_u8(to[0].add(i), v.0);
        vst1q_u8(to[1].add(i), v.1);
        vst1q_u8(to[2].add(i), v.2);
        i += 16;
    }
    while i < n {
        for k in 0..3 {
            *to[k].add(i) = *px.add(4 * i + k);
        }
        i += 1;
    }
}

unsafe fn merge_part(px: *mut u8, n: usize, from: [*const u8; 3]) {
    let mut i = 0;
    while i + 16 <= n {
        let mut v = vld4q_u8(px.add(4 * i));
        v.0 = vld1q_u8(from[0].add(i));
        v.1 = vld1q_u8(from[1].add(i));
        v.2 = vld1q_u8(from[2].add(i));
        vst4q_u8(px.add(4 * i), v);
        i += 16;
    }
    while i < n {
        for k in 0..3 {
            *px.add(4 * i + k) = *from[k].add(i);
        }
        i += 1;
    }
}

unsafe fn mergeconst_part(px: *mut u8, n: usize, from: [*const u8; 3], alpha: u8) {
    let mut i = 0;
    while i + 16 <= n {
        let v = uint8x16x4_t(
            vld1q_u8(from[0].add(i)),
            vld1q_u8(from[1].add(i)),
            vld1q_u8(from[2].add(i)),
            vdupq_n_u8(alpha),
        );
        vst4q_u8(px.add(4 * i), v);
        i += 16;
    }
    while i < n {
        for k in 0..3 {
            *px.add(4 * i + k) = *from[k].add(i);
        }
        *px.add(4 * i + 3) = alpha;
        i += 1;
    }
}

unsafe extern "C" {
    fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
}

fn interactive() {
    unsafe { pthread_set_qos_class_self_np(0x21, 0) };
}

#[derive(Clone, Copy)]
struct P<T>(T);
unsafe impl<T> Sync for P<T> {}
unsafe impl<T> Send for P<T> {}

#[derive(Clone, Copy)]
enum How {
    Serial,
    /// Bands from an atomic counter; helpers of the current pool; the caller spins this many microseconds at the end.
    Queue(u128),
    /// rayon's parallel iterator.
    Par,
}

/// Calls `work(first, len)` on bands of `band` of `n` elements.
fn bands(how: How, n: usize, band: usize, work: &(dyn Fn(usize, usize) + Sync)) {
    let count = n.div_ceil(band.max(1));
    let one = |i: usize| work(i * band, band.min(n - i * band));
    match how {
        How::Serial => work(0, n),
        How::Par => {
            use rayon::prelude::*;
            (0..count).into_par_iter().for_each(one);
        }
        How::Queue(spin) => {
            let threads = rayon::current_num_threads();
            if threads < 2 {
                return work(0, n);
            }
            let next = AtomicUsize::new(0);
            let drain = || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= count {
                    break;
                }
                one(i);
            };
            let left = AtomicUsize::new(threads - 1);
            rayon::in_place_scope(|scope| {
                for _ in 1..threads {
                    scope.spawn(|_| {
                        drain();
                        left.fetch_sub(1, Ordering::Release);
                    });
                }
                drain();
                let begin = Instant::now();
                while left.load(Ordering::Acquire) != 0 && begin.elapsed().as_micros() < spin {
                    std::hint::spin_loop();
                }
            });
        }
    }
}

fn fresh(n: usize) -> Vec<u8> {
    Vec::with_capacity(n)
}

fn sample(mut f: impl FnMut()) -> f64 {
    let mut batch = |calls: usize| {
        let start = Instant::now();
        (0..calls).for_each(|_| f());
        start.elapsed().as_secs_f64() * 1000.0 / calls as f64
    };
    batch(1);
    let first = batch(1);
    let calls = (2.0 / first.max(1e-6)).ceil().clamp(1.0, 10_000.0) as usize;
    let started = Instant::now();
    let mut samples = Vec::new();
    while samples.len() < 3 || (samples.len() < 30 && started.elapsed().as_secs_f64() * 1000.0 < 60.0) {
        samples.push(batch(calls));
    }
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

fn how_of(name: &str, n: usize) -> (How, usize) {
    let threads = rayon::current_num_threads();
    match name {
        "serial" => (How::Serial, n),
        "q64" => (How::Queue(50), 1 << 16),
        "q16" => (How::Queue(50), 1 << 14),
        "q256" => (How::Queue(50), 1 << 18),
        "q8t" => (How::Queue(50), n.div_ceil(threads * 8)),
        "q64nospin" => (How::Queue(0), 1 << 16),
        "q64spin500" => (How::Queue(500), 1 << 16),
        "par64" => (How::Par, 1 << 16),
        "par8t" => (How::Par, n.div_ceil(threads * 8)),
        "static" => (How::Queue(50), n.div_ceil(threads)),
        other => panic!("unknown hand-out {other}"),
    }
}

fn gray(img: &RgbaImage, variant: &str) -> f64 {
    let n = (img.width() * img.height()) as usize;
    let px = P(img.as_raw().as_ptr());
    let check = oxipix_core::luma::rgba_to_luma_vec(img);
    if let Some(mode) = variant.strip_prefix('m') {
        let mode: usize = mode.trim_end_matches("qos").parse().expect("a mode");
        oxipix_core::pixels::DIAG.store(mode, Ordering::Relaxed);
        assert!(oxipix_core::luma::rgba_to_luma_vec(img) == check, "the mode changes the output");
        return sample(|| {
            std::hint::black_box(oxipix_core::luma::rgba_to_luma_vec(img));
        });
    }
    if variant == "cur" {
        return sample(|| {
            std::hint::black_box(oxipix_core::luma::rgba_to_luma_vec(img));
        });
    }
    if let Some(how) = variant.strip_prefix("touch_") {
        let (how, band) = how_of(how, n);
        return sample(|| {
            let mut out = fresh(n);
            let to = P(out.as_mut_ptr());
            bands(how, n, band, &|first, len| unsafe {
                let to = to;
                let mut i = first;
                while i < first + len {
                    *to.0.add(i) = 1;
                    i += 4096;
                }
            });
            std::hint::black_box(&mut out);
        });
    }
    let (how, place) = variant.rsplit_once('_').expect("how_place");
    let (how, band) = how_of(how, n);
    let run = move |to: P<*mut u8>| {
        bands(how, n, band, &|first, len| unsafe {
            let (px, to) = (px, to);
            grey_part(px.0.add(4 * first), len, to.0.add(first));
        });
    };
    let mut kept = vec![0u8; n];
    run(P(kept.as_mut_ptr()));
    assert!(kept == check, "the copy of the kernel differs");
    match place {
        "fresh" => sample(|| {
            let mut out = fresh(n);
            run(P(out.as_mut_ptr()));
            unsafe { out.set_len(n) };
            std::hint::black_box(&out);
        }),
        "reuse" => sample(|| {
            run(P(kept.as_mut_ptr()));
            std::hint::black_box(&kept);
        }),
        other => panic!("unknown place {other}"),
    }
}

fn planes(img: &mut RgbaImage, variant: &str) -> f64 {
    use oxipix_core::pixels::{merge, pixels, pixels_mut, split};
    let n = (img.width() * img.height()) as usize;
    let made: [Vec<u8>; 3] = split(pixels(img));
    if let Some(mode) = variant.strip_prefix("cur").filter(|m| !m.is_empty()) {
        oxipix_core::pixels::DIAG.store(mode.parse().expect("a mode"), Ordering::Relaxed);
        let before = img.clone();
        oxipix_mosaic::map_rgb_channels(img, |_, plane, _, _| plane.to_vec());
        assert!(*img == before, "the mode changes the picture");
        return sample(|| {
            oxipix_mosaic::map_rgb_channels(img, |_, plane, _, _| plane.to_vec());
            std::hint::black_box(&img);
        });
    }
    if let Some(mode) = variant.strip_prefix("splitm") {
        oxipix_core::pixels::DIAG.store(mode.parse().expect("a mode"), Ordering::Relaxed);
        return sample(|| {
            std::hint::black_box(split::<3>(pixels(img)));
        });
    }
    if let Some(mode) = variant.strip_prefix("mergem") {
        oxipix_core::pixels::DIAG.store(mode.parse().expect("a mode"), Ordering::Relaxed);
        let rest = Some(pixels(img)[0]);
        return sample(|| {
            oxipix_core::pixels::merge_with_rest(pixels_mut(img), made.each_ref().map(Vec::as_slice), rest);
            std::hint::black_box(&img);
        });
    }
    match variant {
        "old" => sample(|| {
            let copies = split::<3>(pixels(img)).map(|p| p.to_vec());
            merge(pixels_mut(img), copies.each_ref().map(Vec::as_slice));
            std::hint::black_box(&img);
        }),
        "cur" => sample(|| {
            oxipix_mosaic::map_rgb_channels(img, |_, plane, _, _| plane.to_vec());
            std::hint::black_box(&img);
        }),
        "split_cur" => sample(|| {
            std::hint::black_box(split::<3>(pixels(img)));
        }),
        "merge_cur" => sample(|| {
            merge(pixels_mut(img), made.each_ref().map(Vec::as_slice));
            std::hint::black_box(&img);
        }),
        "copy3" => sample(|| {
            std::hint::black_box(made.each_ref().map(|p| p.to_vec()));
        }),
        _ => {
            let (part, how) = variant.split_once('_').expect("part_how");
            let (how, band) = how_of(how, n);
            let px = P(img.as_mut_ptr());
            let split_n = move || {
                let mut out = [fresh(n), fresh(n), fresh(n)];
                let to = P(out.each_mut().map(|p| p.as_mut_ptr()));
                bands(how, n, band, &|first, len| unsafe {
                    let (px, to) = (px, to);
                    split_part(px.0.add(4 * first), len, to.0.map(|p| p.add(first)));
                });
                out.iter_mut().for_each(|p| unsafe { p.set_len(n) });
                out
            };
            let merge_n = move |from: &[Vec<u8>; 3]| {
                let from = P(from.each_ref().map(|p| p.as_ptr()));
                bands(how, n, band, &|first, len| unsafe {
                    let (px, from) = (px, from);
                    merge_part(px.0.add(4 * first), len, from.0.map(|p| p.add(first)));
                });
            };
            let before = img.as_raw().clone();
            let got = split_n();
            assert!(got == made, "split differs");
            merge_n(&got);
            assert!(*img.as_raw() == before, "merge differs");
            match part {
                "neon" => sample(|| {
                    let copies = split_n().map(|p| p.to_vec());
                    merge_n(&copies);
                }),
                "splitneon" => sample(|| {
                    std::hint::black_box(split_n());
                }),
                "mergeneon" => sample(|| merge_n(&made)),
                "mergeconst" | "mixconst" => {
                    let alpha = before[3];
                    assert!(before.chunks_exact(4).all(|p| p[3] == alpha));
                    let merge_c = move |from: &[Vec<u8>; 3]| {
                        let from = P(from.each_ref().map(|p| p.as_ptr()));
                        bands(how, n, band, &|first, len| unsafe {
                            let (px, from) = (px, from);
                            mergeconst_part(px.0.add(4 * first), len, from.0.map(|p| p.add(first)), alpha);
                        });
                    };
                    merge_c(&made);
                    assert!(*img.as_raw() == before, "merge with a constant differs");
                    if part == "mergeconst" {
                        sample(|| merge_c(&made))
                    } else {
                        sample(|| {
                            let copies = split::<3>(pixels(img)).map(|p| p.to_vec());
                            merge_c(&copies);
                        })
                    }
                }
                other => panic!("unknown part {other}"),
            }
        }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (w, h) = a[2].split_once('x').expect("WxH");
    let (w, h): (u32, u32) = (w.parse().expect("w"), h.parse().expect("h"));
    let mut state = 12345u32;
    let bytes: Vec<u8> = (0..4 * w as usize * h as usize)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        })
        .collect();
    let mut bytes = bytes;
    if a[1] == "planes" {
        bytes.chunks_exact_mut(4).for_each(|p| p[3] = 255);
    }
    let qos = a[4].contains("qos");
    if qos {
        interactive();
        rayon::ThreadPoolBuilder::new().start_handler(|_| interactive()).build_global().expect("global");
    }
    let mut img = RgbaImage::from_raw(w, h, bytes).expect("size");
    let variant = a[4].clone();
    let kind = a[1].clone();
    let mut run = move || match kind.as_str() {
        "gray" => gray(&img, &variant),
        "planes" => planes(&mut img, &variant),
        other => panic!("unknown kind {other}"),
    };
    let threads = match a[3].as_str() {
        "one" => Some(1),
        "all" => Some(0),
        "direct" => None,
        other => panic!("unknown mode {other}"),
    };
    let ms = match threads {
        Some(t) => {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(t);
            let pool = if qos { pool.start_handler(|_| interactive()) } else { pool };
            pool.build().expect("pool").install(run)
        }
        None => run(),
    };
    println!("{ms}");
}
