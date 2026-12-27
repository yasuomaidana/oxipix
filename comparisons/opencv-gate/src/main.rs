//! `cvg-bench prep <data> <assets>`: writes the raw input pictures both sides read.
//! `cvg-bench cell <data> <kernel> <WxH> <mode>`: one round of one cell, as JSON.
//! `cvg-bench compare <data> <kernel> <WxH> <file> [mode] [file]`: how far one output is from the one OpenCV wrote. The
//! second file is what OpenCV wrote with all threads, if the first one is not, see [`compare::reference`].
//! `cvg-bench selfcheck <data> <kernel> <WxH> <damage> [damage]`: how far a damaged output is from the right one.
//! With the second damage, from an OpenCV whose output with one thread is damaged like that and with all threads is not.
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
            let files = (Path::new(&a[5]), Path::new(a.get(7).unwrap_or(&a[5])));
            compare(Path::new(&a[2]), &a[3], &a[4], files, mode);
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

fn compare(data: &Path, kernel: &str, size: &str, theirs: (&Path, &Path), mode: &str) {
    let mut op = build(data, kernel, size);
    let ours = within(conditions(mode).0, move || op(true)).expect("an output");
    let read = |file: &Path| std::fs::read(file).expect("the output of OpenCV");
    print_report(&ours.data, &read(theirs.0), &read(theirs.1));
}

/// The differences from OpenCV's output with one thread or, where [`compare::reference`] says so, with `all`.
fn print_report(ours: &compare::Data, alone: &[u8], all: &[u8]) {
    let (theirs, split) = compare::reference(ours, alone, all);
    let report = compare::report(ours, theirs);
    println!("{{\"split\": {split}, {}", &report[1..]);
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
    let opponent = |damage| damaged(data, kernel, size, damage).data.opponent();
    let all = opponent("none");
    let alone = alone.map_or_else(|| all.clone(), opponent);
    print_report(&ours, &alone, &all);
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
