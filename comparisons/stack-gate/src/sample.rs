//! One round's timing of one cell, with the same rule as `gate.cpp`.

use std::time::Instant;

/// Which clock a cell is measured with.
#[derive(Clone, Copy)]
pub enum Clock {
    /// Process CPU time: the one-thread cells.
    Cpu,
    /// Wall clock: the all-thread cells.
    Wall,
}

/// A sample batches calls until it lasts about this long, so that the CPU clock's resolution does not matter.
const SAMPLE_MS: f64 = 2.0;
/// Samples are taken until this much time has passed (at least [`MIN_SAMPLES`], at most [`MAX_SAMPLES`]).
const ROUND_MS: f64 = 60.0;
const MIN_SAMPLES: usize = 3;
const MAX_SAMPLES: usize = 30;

/// Milliseconds per call of one batch of `calls`.
fn batch(clock: Clock, calls: usize, f: &mut impl FnMut()) -> f64 {
    let run = |f: &mut dyn FnMut()| (0..calls).for_each(|_| f());
    let spent = match clock {
        Clock::Cpu => {
            let start = cpu_time::ProcessTime::now();
            run(f);
            start.elapsed()
        }
        Clock::Wall => {
            let start = Instant::now();
            run(f);
            start.elapsed()
        }
    };
    spent.as_secs_f64() * 1000.0 / calls as f64
}

/// The median of `values`, which are sorted in place.
pub fn median(values: &mut [f64]) -> f64 {
    values.sort_by(f64::total_cmp);
    values.get(values.len() / 2).copied().unwrap_or(0.0)
}

/// Pause before every timed call of [`spaced`], long enough for idle workers to go to sleep.
const PAUSE: std::time::Duration = std::time::Duration::from_millis(2);

/// The median wall time of one call when the calls are [`PAUSE`] apart.
pub fn spaced(mut f: impl FnMut()) -> f64 {
    f();
    let mut samples: Vec<f64> = (0..MAX_SAMPLES)
        .map(|_| {
            std::thread::sleep(PAUSE);
            batch(Clock::Wall, 1, &mut f)
        })
        .collect();
    median(&mut samples)
}

/// Warm-up, then the median time of one call.
pub fn sample(clock: Clock, mut f: impl FnMut()) -> f64 {
    f();
    let first = batch(Clock::Wall, 1, &mut f);
    let calls = (SAMPLE_MS / first.max(1e-6)).ceil().clamp(1.0, 10_000.0) as usize;
    let started = Instant::now();
    let mut samples = Vec::new();
    while samples.len() < MIN_SAMPLES
        || (samples.len() < MAX_SAMPLES && started.elapsed().as_secs_f64() * 1000.0 < ROUND_MS)
    {
        samples.push(batch(clock, calls, &mut f));
    }
    median(&mut samples)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_clocks_time_a_call() {
        for clock in [Clock::Cpu, Clock::Wall] {
            let ms = sample(clock, || {
                std::hint::black_box((0..1000u64).map(std::hint::black_box).sum::<u64>());
            });
            assert!((0.0..100.0).contains(&ms));
        }
    }
}
