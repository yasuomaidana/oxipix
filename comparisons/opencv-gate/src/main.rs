//! `cvg-bench prep <data> <assets>`: writes the raw input pictures both sides read.
//! `cvg-bench cell <data> <kernel> <WxH> <mode>`: one round of one cell, as JSON.
//! Modes: `one` (rayon pool of 1, process CPU time), `all` (inside a pool of all threads, wall clock, as the guide
//! harness does), `direct` (called from the main thread, outside any pool, wall clock).

mod cases;
mod inputs;
mod sample;

use sample::{Clock, sample, spaced};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    #[cfg(feature = "variant")]
    if let Ok(v) = std::env::var("OXI_VARIANT") {
        oxipix_imgproc::warp::set_variant(v.parse().expect("a number"));
    }
    match a[1].as_str() {
        "prep" => inputs::prep(Path::new(&a[2]), Path::new(&a[3]), &a[4..]),
        "cell" => cell(Path::new(&a[2]), &a[3], &a[4], &a[5]),
        "spin" => spin(Path::new(&a[2]), &a[3], &a[4]),
        other => panic!("unknown command {other}"),
    }
}

fn cell(data: &Path, kernel: &str, size: &str, mode: &str) {
    let (w, h) = inputs::parse_size(size);
    let Some(mut op) = cases::build(&inputs::Inputs::new(data, w, h), kernel) else {
        eprintln!("unavailable at this ref: {kernel}");
        std::process::exit(3);
    };
    let (threads, clock) = match mode {
        "one" => (Some(1), Clock::Cpu),
        "all" => (Some(0), Clock::Wall),
        "direct" | "spaced" => (None, Clock::Wall),
        "spacedall" => (Some(0), Clock::Wall),
        other => panic!("unknown mode {other}"),
    };
    let apart = mode.starts_with("spaced");
    let mut run = move || {
        let d = op(true).expect("a fingerprint");
        let mut call = || {
            op(false);
        };
        let ms = if apart {
            spaced(&mut call)
        } else {
            sample(clock, &mut call)
        };
        (ms, d)
    };
    let (ms, d) = match threads {
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("a rayon pool")
            .install(run),
        None => run(),
    };
    println!(
        "{{\"ms\": {ms}, \"w\": {}, \"h\": {}, \"mean\": {}}}",
        d.0, d.1, d.2
    );
}

/// `spin <data> <kernel> <WxH>`: the kernel on one thread for four seconds, for a profiler.
fn spin(data: &Path, kernel: &str, size: &str) {
    let (w, h) = inputs::parse_size(size);
    let mut op = cases::build(&inputs::Inputs::new(data, w, h), kernel).expect("kernel");
    rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool")
        .install(move || {
            let begin = std::time::Instant::now();
            let mut calls = 0u64;
            while begin.elapsed().as_secs() < 4 {
                op(false);
                calls += 1;
            }
            eprintln!("{calls} calls, {:.1} us each", 4e6 / calls as f64);
        });
}
