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
    match a[1].as_str() {
        "prep" => inputs::prep(Path::new(&a[2]), Path::new(&a[3]), &a[4..]),
        "cell" => cell(Path::new(&a[2]), &a[3], &a[4], &a[5]),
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
        "direct" | "spaced" | "thread" => (None, Clock::Wall),
        "spacedall" => (Some(0), Clock::Wall),
        other => panic!("unknown mode {other}"),
    };
    let apart = mode.starts_with("spaced");
    let diag = std::env::var_os("CVG_DIAG").is_some();
    let mut run = move || {
        let d = op(true).expect("a fingerprint");
        // Diagnostics (bench branch): a few calls first, so that the allocator has settled.
        (0..3).for_each(|_| {
            op(false);
        });
        let calls = std::cell::Cell::new(0u64);
        let before = minor_faults();
        let mut call = || {
            calls.set(calls.get() + 1);
            op(false);
        };
        let ms = if apart {
            spaced(&mut call)
        } else {
            sample(clock, &mut call)
        };
        if diag {
            let faults = (minor_faults() - before) as f64 / calls.get() as f64;
            eprintln!("faults_per_call {faults:.1} calls {}", calls.get());
            malloc_report();
        }
        (ms, d)
    };
    let (ms, d) = match (mode, threads) {
        // A plain thread that is neither the main one nor one of a pool.
        ("thread", _) => std::thread::spawn(run).join().expect("the thread"),
        (_, Some(n)) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("a rayon pool")
            .install(run),
        (_, None) => run(),
    };
    println!(
        "{{\"ms\": {ms}, \"w\": {}, \"h\": {}, \"mean\": {}}}",
        d.0, d.1, d.2
    );
}

/// Minor page faults of the process so far (all threads), 0 where `/proc` has none.
fn minor_faults() -> u64 {
    let stat = std::fs::read_to_string("/proc/self/stat").unwrap_or_default();
    let fields = stat.rsplit(')').next().unwrap_or("");
    fields
        .split_whitespace()
        .nth(7)
        .and_then(|v| v.parse().ok())
        .unwrap_or(0)
}

/// glibc's per-arena totals on stderr.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn malloc_report() {
    unsafe extern "C" {
        fn malloc_stats();
    }
    // SAFETY: `malloc_stats` takes no argument and only prints.
    unsafe { malloc_stats() };
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn malloc_report() {}
