//! `cvg-bench prep <data> <assets>`: writes the raw input pictures both sides read.
//! `cvg-bench cell <data> <kernel> <WxH> <mode>`: one round of one cell, as JSON.
//! `cvg-bench compare <data> <kernel> <WxH> <file>`: how far one output is from the one OpenCV wrote to the file.
//! `cvg-bench selfcheck <data> <kernel> <WxH> <damage>`: how far a damaged output is from the undamaged one.
//! Modes: `one` (rayon pool of 1, process CPU time), `all` (inside a pool of all threads, wall clock, as the guide
//! harness does), `direct` (called from the main thread, outside any pool, wall clock).

mod cases;
mod compare;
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
        "compare" => compare(Path::new(&a[2]), &a[3], &a[4], Path::new(&a[5])),
        "selfcheck" => selfcheck(Path::new(&a[2]), &a[3], &a[4], &a[5]),
        other => panic!("unknown command {other}"),
    }
}

fn build(data: &Path, kernel: &str, size: &str) -> cases::Op {
    let (w, h) = inputs::parse_size(size);
    cases::build(&inputs::Inputs::new(data, w, h), kernel).unwrap_or_else(|| {
        eprintln!("unavailable at this ref: {kernel}");
        std::process::exit(3);
    })
}

fn compare(data: &Path, kernel: &str, size: &str, theirs: &Path) {
    let ours = build(data, kernel, size)(true).expect("an output");
    let theirs = std::fs::read(theirs).expect("the output of OpenCV");
    println!("{}", compare::report(&ours.data, &theirs));
}

fn selfcheck(data: &Path, kernel: &str, size: &str, damage: &str) {
    let mut ours = build(data, kernel, size)(true).expect("an output");
    ours.data.perfect();
    let whole = ours.data.raw();
    if damage != "none" {
        ours.data.damage(damage, ours.digest.1 as usize);
    }
    println!("{}", compare::report(&ours.data, &whole));
}

fn cell(data: &Path, kernel: &str, size: &str, mode: &str) {
    let mut op = build(data, kernel, size);
    let (threads, clock) = match mode {
        "one" => (Some(1), Clock::Cpu),
        "all" => (Some(0), Clock::Wall),
        "direct" | "spaced" => (None, Clock::Wall),
        "spacedall" => (Some(0), Clock::Wall),
        other => panic!("unknown mode {other}"),
    };
    let apart = mode.starts_with("spaced");
    let mut run = move || {
        let d = op(true).expect("a fingerprint").digest;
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
