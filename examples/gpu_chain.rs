//! One operation or a chain of them: threads against WGPU (OXI-111).
//!
//! For chains of N 3x3 filters and N perspective warps on RGBA pictures it times
//! - `cpu 1t` and `cpu all`: the `imgproc` kernels on one thread and on every thread, one after the other;
//! - `gpu rt`: today's `gpu_filter3x3` / `gpu_warp_perspective`, each with upload and readback;
//! - `gpu chain`: one upload, N dispatches in one command encoder, one readback (`GpuContext::chain`);
//! - `transfer`: upload and readback only.
//!
//! Run with `cargo run --release --example gpu_chain --features gpu,parallel` on a quiet machine: the first line
//! prints the load average, and numbers taken above about 10 should not be trusted.

use image::{Rgba, RgbaImage};
use oxipix::gpu::{
    Convolve3x3, GAUSSIAN_3X3 as BLUR, GpuChain, GpuContext, GpuImageExt, WarpPerspective,
};
use oxipix::imgproc::{filter2d, warp};
use std::time::Instant;

const SHARPEN: [f32; 9] = [0.0, -1.0, 0.0, -1.0, 5.0, -1.0, 0.0, -1.0, 0.0];
/// A mild perspective, destination to source.
const WARP: [f32; 9] = [1.0, 0.02, 1.0, 0.01, 1.0, 1.0, 0.00001, 0.0, 1.0];

/// Median wall time in milliseconds of nine runs after two warm-up runs.
fn median_ms(mut f: impl FnMut()) -> f64 {
    let mut time = || {
        let start = Instant::now();
        f();
        start.elapsed().as_secs_f64() * 1000.0
    };
    time();
    time();
    let mut samples: Vec<f64> = std::iter::repeat_with(&mut time).take(9).collect();
    samples.sort_by(f64::total_cmp);
    samples[4]
}

fn load_average() -> String {
    std::process::Command::new("uptime")
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

/// `n` steps alternating blur and sharpen (or `n` warps).
fn kernels(n: usize) -> Vec<[f32; 9]> {
    (0..n)
        .map(|i| if i % 2 == 0 { BLUR } else { SHARPEN })
        .collect()
}

fn cpu_filters(img: &RgbaImage, n: usize) -> RgbaImage {
    kernels(n)
        .iter()
        .fold(img.clone(), |cur, k| filter2d::filter2d(&cur, k, 3))
}

fn cpu_warps(img: &RgbaImage, n: usize) -> RgbaImage {
    (0..n).fold(img.clone(), |cur, _| {
        warp::warp_perspective(&cur, &WARP, img.dimensions())
    })
}

fn gpu_round_trips(img: &RgbaImage, warps: bool, n: usize) -> RgbaImage {
    if warps {
        (0..n).fold(img.clone(), |cur, _| {
            cur.gpu_warp_perspective(&WARP, cur.width(), cur.height())
        })
    } else {
        kernels(n)
            .iter()
            .fold(img.clone(), |cur, k| cur.gpu_filter3x3(k))
    }
}

/// The `n` operations as a resident chain on pictures of `width` x `height`.
fn gpu_chain(ctx: &GpuContext, (width, height): (u32, u32), warps: bool, n: usize) -> GpuChain<'_> {
    if warps {
        let op = WarpPerspective {
            inv_h: WARP,
            width,
            height,
        };
        (0..n).fold(ctx.chain(), |chain, _| chain.then(op))
    } else {
        kernels(n).into_iter().fold(ctx.chain(), |chain, kernel| {
            chain.then(Convolve3x3 { kernel })
        })
    }
}

/// Uploads `img`, runs `chain` and reads the result back.
fn through_gpu(ctx: &GpuContext, chain: Option<&GpuChain>, img: &RgbaImage) {
    let input = ctx.upload(img).unwrap();
    let output = chain.map(|chain| chain.run(&input).unwrap());
    let result = output.as_ref().unwrap_or(&input);
    std::hint::black_box(result.download::<Rgba<u8>>().unwrap());
}

/// CPU time of `n` operations inside `pool`.
fn cpu_ms(pool: &rayon::ThreadPool, img: &RgbaImage, warps: bool, n: usize) -> f64 {
    pool.install(|| {
        median_ms(|| {
            let out = if warps {
                cpu_warps(img, n)
            } else {
                cpu_filters(img, n)
            };
            std::hint::black_box(out);
        })
    })
}

/// One table row: every arm for a chain of `n` operations on `img`.
fn row(
    ctx: &GpuContext,
    pools: [&rayon::ThreadPool; 2],
    img: &RgbaImage,
    warps: bool,
    n: usize,
) -> String {
    let chain = gpu_chain(ctx, img.dimensions(), warps, n);
    let [one, all] = pools;
    let (c1, ca) = (cpu_ms(one, img, warps, n), cpu_ms(all, img, warps, n));
    let round_trip = median_ms(|| {
        std::hint::black_box(gpu_round_trips(img, warps, n));
    });
    let chain = median_ms(|| through_gpu(ctx, Some(&chain), img));
    format!("{n:>3} | {c1:>8.2}  {ca:>8.2}  | {round_trip:>8.2}  {chain:>9.2}")
}

fn picture(w: u32, h: u32) -> RgbaImage {
    RgbaImage::from_fn(w, h, |x, y| {
        Rgba([(x % 251) as u8, (y % 241) as u8, ((x + y) % 239) as u8, 255])
    })
}

fn main() {
    let ctx = GpuContext::global().expect("this benchmark needs a GPU adapter");
    println!("{}", load_average());
    println!("adapter: {}", ctx.adapter_name());
    println!("threads: {}", rayon::current_num_threads());
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let all = rayon::ThreadPoolBuilder::new().build().unwrap();
    for (label, warps) in [("filter3x3", false), ("warp", true)] {
        println!("\n== chain of N {label} operations (ms, median of 9)");
        println!(
            "{:<10} {:>3} | {:>9} {:>9} | {:>9} {:>10} {:>9}",
            "size", "N", "cpu 1t", "cpu all", "gpu rt", "gpu chain", "transfer"
        );
        for (name, w, h) in [
            ("640x480", 640u32, 480u32),
            ("1080p", 1920, 1080),
            ("4K", 3840, 2160),
        ] {
            let img = picture(w, h);
            let transfer = median_ms(|| through_gpu(ctx, None, &img));
            for n in [1usize, 2, 4, 8, 16] {
                println!(
                    "{name:<10} {} | {transfer:>8.2}",
                    row(ctx, [&one, &all], &img, warps, n)
                );
            }
        }
    }
}
