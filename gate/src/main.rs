//! `gate <op> <st|mt> <width> <height> <channels>`: median milliseconds of one oxipix call.
use image::{GrayImage, ImageBuffer, Pixel, RgbImage, RgbaImage};
use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};
use oxipix_imgproc::orb::{OrbParams, orb_detect_and_compute};
use oxipix_imgproc::{features::fast, pyramid::pyr_down, pyramid::pyr_up};

include!("input.rs");

fn now(clock: libc::clockid_t) -> f64 {
    let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    // SAFETY: `t` is a valid timespec to write to.
    unsafe { libc::clock_gettime(clock, &mut t) };
    t.tv_sec as f64 + t.tv_nsec as f64 * 1e-9
}

fn time<T>(clock: libc::clockid_t, mut f: impl FnMut() -> T) {
    let mut n = 1u32;
    loop {
        let t = now(clock);
        for _ in 0..n {
            std::hint::black_box(f());
        }
        if now(clock) - t > 0.05 {
            break;
        }
        n *= 2;
    }
    let reps = n.div_ceil(2);
    let mut v: Vec<f64> = (0..5)
        .map(|_| {
            let t = now(clock);
            for _ in 0..reps {
                std::hint::black_box(f());
            }
            (now(clock) - t) / f64::from(reps) * 1e3
        })
        .collect();
    v.sort_by(f64::total_cmp);
    println!("{}", v[2]);
}

fn pyramid<P: Pixel<Subpixel = u8>>(up: bool, clock: libc::clockid_t, image: ImageBuffer<P, Vec<u8>>) {
    if up {
        time(clock, || pyr_up(&image));
    } else {
        time(clock, || pyr_down(&image));
    }
}

/// The output size of `resize_down12` (the 1.2 step of an ORB pyramid), `resize_half` and `resize_up2`.
fn target(op: &str, w: u32, h: u32) -> (u32, u32) {
    match op {
        "resize_half" => (w.div_ceil(2), h.div_ceil(2)),
        "resize_up2" => (2 * w, 2 * h),
        _ => ((f64::from(w) / 1.2).round() as u32, (f64::from(h) / 1.2).round() as u32),
    }
}

fn scale<P: Pixel<Subpixel = u8>>(clock: libc::clockid_t, image: ImageBuffer<P, Vec<u8>>, size: (u32, u32)) {
    let compat = match std::env::var("COMPAT").as_deref() {
        Ok("kleidi") => ResizeCompat::KleidiCv,
        _ => ResizeCompat::Portable,
    };
    time(clock, || resize(&image, size.0, size.1, compat));
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (op, mode) = (a[1].as_str(), a[2].as_str());
    let (w, h, c): (u32, u32, u32) = (a[3].parse().unwrap(), a[4].parse().unwrap(), a[5].parse().unwrap());
    let clock = if mode == "st" { libc::CLOCK_PROCESS_CPUTIME_ID } else { libc::CLOCK_MONOTONIC };
    let data = input(op, w as usize, h as usize, c as usize);
    if op.starts_with("fast") {
        let image = GrayImage::from_raw(w, h, data).unwrap();
        return time(clock, || fast(&image, 20, true));
    }
    if op == "orb_scene" {
        let image = GrayImage::from_raw(w, h, data).unwrap();
        let params = OrbParams::default();
        let found = orb_detect_and_compute(&image, &params).unwrap().0.len();
        eprintln!("keypoints {found}");
        while std::env::var_os("LOOP").is_some() {
            std::hint::black_box(orb_detect_and_compute(&image, &params).unwrap());
        }
        return time(clock, || orb_detect_and_compute(&image, &params).unwrap());
    }
    if op.starts_with("resize") {
        let size = target(op, w, h);
        return match c {
            1 => scale(clock, GrayImage::from_raw(w, h, data).unwrap(), size),
            3 => scale(clock, RgbImage::from_raw(w, h, data).unwrap(), size),
            _ => scale(clock, RgbaImage::from_raw(w, h, data).unwrap(), size),
        };
    }
    let up = op == "pyr_up";
    match c {
        1 => pyramid(up, clock, GrayImage::from_raw(w, h, data).unwrap()),
        3 => pyramid(up, clock, RgbImage::from_raw(w, h, data).unwrap()),
        _ => pyramid(up, clock, RgbaImage::from_raw(w, h, data).unwrap()),
    }
}
