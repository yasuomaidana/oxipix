//! `cvg-bench prep <data> <assets>`: writes the raw input pictures both sides read.
//! `cvg-bench cell <data> <kernel> <WxH> <mode>`: one round of one cell, as JSON.
//! `cvg-bench compare <data> <kernel> <WxH> <file> [mode]`: how far one output is from the one OpenCV wrote.
//! `cvg-bench selfcheck <data> <kernel> <WxH> <damage> [damage]`: how far a damaged output is from the undamaged one. With
//! the second damage, from an OpenCV whose output with one thread is damaged like that and with all threads is not.
//! `cvg-bench dump <data> <kernel> <WxH> <file>`: writes one output in the form of `gate_cpp ... dump`.
//! Modes: `one` (rayon pool of 1, process CPU time), `all` (inside a pool of all threads, wall clock, as the guide
//! harness does), `direct` (called from the main thread, outside any pool, wall clock).

mod cases;
mod compare;
mod damage;
mod edge;
mod found;
mod inputs;
mod page;
mod placement;
mod sample;

use sample::{Clock, sample, spaced};
use std::path::Path;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "prep" => inputs::prep(Path::new(&a[2]), Path::new(&a[3]), &a[4..]),
        "cell" => cell(Path::new(&a[2]), &a[3], &a[4], &a[5]),
        "compare" => {
            let mode = a.get(6).map_or("direct", String::as_str);
            compare(Path::new(&a[2]), &a[3], &a[4], Path::new(&a[5]), mode);
        }
        "selfcheck" => {
            let alone = a.get(6).map(String::as_str);
            selfcheck(Path::new(&a[2]), &a[3], &a[4], &a[5], alone);
        }
        "dump" => std::fs::write(&a[5], output(Path::new(&a[2]), &a[3], &a[4]).data.raw())
            .expect("a writable file"),
        other => panic!("unknown command {other}"),
    }
}

/// `found`, or the exit that marks a kernel the measured ref does not have.
fn available<T>(found: Option<T>, kernel: &str) -> T {
    found.unwrap_or_else(|| {
        eprintln!("unavailable at this ref: {kernel}");
        std::process::exit(3);
    })
}

fn inputs(data: &Path, size: &str) -> inputs::Inputs {
    let (w, h) = inputs::parse_size(size);
    inputs::Inputs::new(data, w, h)
}

fn build(data: &Path, kernel: &str, size: &str) -> cases::Op {
    available(cases::build(&inputs(data, size), kernel), kernel)
}

fn output(data: &Path, kernel: &str, size: &str) -> cases::Output {
    build(data, kernel, size)(true).expect("an output")
}

/// The threads and the clock of a mode; no number of threads means outside of any pool.
fn conditions(mode: &str) -> (Option<usize>, Clock) {
    match mode {
        "one" => (Some(1), Clock::Cpu),
        "all" => (Some(0), Clock::Wall),
        "direct" | "spaced" => (None, Clock::Wall),
        "spacedall" => (Some(0), Clock::Wall),
        other => panic!("unknown mode {other}"),
    }
}

/// Runs `call` in a rayon pool of `threads`.
fn within<T: Send>(threads: Option<usize>, call: impl FnOnce() -> T + Send) -> T {
    match threads {
        Some(n) => rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .expect("a rayon pool")
            .install(call),
        None => call(),
    }
}

fn compare(data: &Path, kernel: &str, size: &str, theirs: &Path, mode: &str) {
    let mut op = build(data, kernel, size);
    let ours = within(conditions(mode).0, move || op(true)).expect("an output");
    let theirs = std::fs::read(theirs).expect("the output of OpenCV");
    println!("{}", compare::report(&ours.data, &theirs));
}

/// The output that is known to be right, made wrong.
fn damaged(data: &Path, kernel: &str, size: &str, damage: &str) -> cases::Output {
    let mut right = available(cases::perfect(&inputs(data, size), kernel), kernel);
    if damage != "none" {
        right.data.damage(damage, right.digest.1 as usize);
    }
    right
}

fn selfcheck(data: &Path, kernel: &str, size: &str, damage: &str, alone: Option<&str>) {
    let ours = damaged(data, kernel, size, damage).data;
    let opponent = damaged(data, kernel, size, alone.unwrap_or("none"))
        .data
        .opponent();
    println!("{}", compare::report(&ours, &opponent));
}

fn cell(data: &Path, kernel: &str, size: &str, mode: &str) {
    let mut op = build(data, kernel, size);
    let (threads, clock) = conditions(mode);
    let apart = mode.starts_with("spaced");
    let run = move || {
        let first = op(true).expect("a fingerprint");
        let d = (first.digest, first.data.numbers());
        drop(first);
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
    let (ms, d) = within(threads, run);
    println!(
        "{{\"ms\": {ms}, \"w\": {}, \"h\": {}, \"mean\": {}, \"values\": {:?}}}",
        d.0.0, d.0.1, d.0.2, d.1
    );
}
