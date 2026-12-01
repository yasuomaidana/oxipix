//! Profiling harness for `phase_correlate` against `cv::phaseCorrelate` (OXI-120).
//!
//! `cargo run --release --example prof_phase --features parallel` times 256x256, 1080p and A4 grey noise on one
//! thread (CPU time, lower quartile of 25 runs) and on all threads (wall clock). With `fixtures <dir>` it writes
//! fixture pairs as PNG and prints this crate's answer for each, for comparison with OpenCV.

use image::{GrayImage, Luma, imageops::crop_imm};
use oxipix::imgproc::phase::phase_correlate;
use std::time::Instant;

unsafe extern "C" {
    fn clock() -> std::ffi::c_ulong;
}

fn cpu_ms() -> f64 {
    // SAFETY: `clock` takes no arguments and only reads the process CPU time.
    (unsafe { clock() }) as f64 * 1000.0 / 1_000_000.0
}

fn wall_ms() -> f64 {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

fn quartile(mut f: impl FnMut(), now: fn() -> f64) -> f64 {
    for _ in 0..2 {
        f();
    }
    let mut v: Vec<f64> = (0..25)
        .map(|_| {
            let t = now();
            f();
            now() - t
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 4]
}

/// The grey level of the benchmark noise at `(x, y)`: the top byte of a coordinate hash.
fn hash(x: u32, y: u32, seed: u32) -> u8 {
    ((x.wrapping_mul(0x9E37_79B1) ^ y.wrapping_mul(0x85EB_CA77) ^ seed).wrapping_mul(0xC2B2_AE3D)
        >> 24) as u8
}

fn noise(w: u32, h: u32, seed: u32) -> GrayImage {
    GrayImage::from_fn(w, h, |x, y| Luma([hash(x, y, seed)]))
}

/// A white page with dark word-like blocks of strokes.
fn document(w: u32, h: u32) -> GrayImage {
    let ink = noise(w, h, 77);
    GrayImage::from_fn(w, h, |x, y| {
        let line = y / 28;
        let in_line = y % 28 > 6 && y % 28 < 22;
        let word = (x + line * 37) / 60;
        let in_word = (x + line * 37) % 60 < 44 && (word * 7 + line * 3) % 5 != 0;
        let stroke = (x * 3 + y) % 9 < 3 || ink.get_pixel(x, y).0[0] < 40;
        let v = if in_line && in_word && stroke {
            30
        } else {
            235
        };
        Luma([v])
    })
}

/// 2x2 area average.
fn half(image: &GrayImage) -> GrayImage {
    GrayImage::from_fn(image.width() / 2, image.height() / 2, |x, y| {
        let s: u32 = [(0, 0), (1, 0), (0, 1), (1, 1)]
            .iter()
            .map(|(u, v)| u32::from(image.get_pixel(2 * x + u, 2 * y + v).0[0]))
            .sum();
        Luma([((s + 2) / 4) as u8])
    })
}

/// `b` taken `(sx, sy)` (in half pixels when `subpixel`) up-left of `a`, so its content moves by it.
fn pair(
    scene: &GrayImage,
    size: (u32, u32),
    (sx, sy): (i32, i32),
    subpixel: bool,
) -> (GrayImage, GrayImage) {
    let k = if subpixel { 2 } else { 1 };
    let at = |dx: i32, dy: i32| {
        let c = crop_imm(
            scene,
            (40 + dx) as u32,
            (40 + dy) as u32,
            size.0 * k,
            size.1 * k,
        )
        .to_image();
        if subpixel { half(&c) } else { c }
    };
    (at(0, 0), at(-sx, -sy))
}

fn fixtures(dir: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let cases: [(&str, (i32, i32), bool, bool); 10] = [
        ("noise_1_0", (1, 0), false, false),
        ("noise_0_2", (0, 2), false, false),
        ("noise_3_m2", (3, -2), false, false),
        ("noise_m7_5", (-7, 5), false, false),
        ("noise_7.5_0", (15, 0), true, false),
        ("noise_1.5_m2.5", (3, -5), true, false),
        ("noise_0.5_7.5", (1, 15), true, false),
        ("doc_3_m2", (3, -2), false, true),
        ("doc_7.5_m1.5", (15, -3), true, true),
        ("doc_m2.5_0.5", (-5, 1), true, true),
    ];
    for (name, shift, subpixel, doc) in cases {
        let (w, h) = (640u32, 480u32);
        let k = if subpixel { 2 } else { 1 };
        let scene = if doc {
            document(w * k + 80, h * k + 80)
        } else {
            noise(w * k + 80, h * k + 80, 9)
        };
        let (a, b) = pair(&scene, (w, h), shift, subpixel);
        a.save(format!("{dir}/{name}_a.png")).unwrap();
        b.save(format!("{dir}/{name}_b.png")).unwrap();
        let s = phase_correlate(&a, &b).unwrap();
        println!("{name} {:.6} {:.6} {:.6}", s.dx, s.dy, s.response);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "fixtures" {
        fixtures(&args[2]);
        return;
    }
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let all = rayon::ThreadPoolBuilder::new().build().unwrap();
    for (name, w, h) in [("256", 256, 256), ("1080p", 1920, 1080), ("a4", 2480, 3508)] {
        let (a, b) = (noise(w, h, 1), noise(w, h, 2));
        let run = || {
            std::hint::black_box(phase_correlate(&a, &b));
        };
        let single = one.install(|| quartile(run, cpu_ms));
        let threaded = all.install(|| quartile(run, wall_ms));
        println!(
            "oxipix {name} 1thread_cpu={single:.2} all{}_wall={threaded:.2}",
            all.current_num_threads()
        );
    }
}
