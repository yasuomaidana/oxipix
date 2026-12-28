//! Keeps the threads of the rayon pool awake for a moment after a resize, for the next one.
//!
//! A rayon thread that finds no work yields a few dozen times and goes to sleep, within tens of microseconds; waking
//! it takes as long again, and the resize of a small picture is over by then. OpenCV's threads (TBB in the Homebrew
//! build) and the Apple pool of this crate keep looking for work for a while instead. [`stay_awake`] gives the
//! threads of the rayon pool the same habit: each gets a task that runs whatever work the pool has, and ends once
//! no resize has finished for [`MICROS`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How long the threads stay awake after a resize, in microseconds: as long as the Apple pool spins before it parks.
const MICROS: u64 = 300;

/// Looks for work this many times between two looks at the clock.
const LOOKS: u32 = 16;

/// When the threads may go to sleep, in nanoseconds on the clock of [`now`].
static UNTIL: AtomicU64 = AtomicU64::new(0);

/// Threads that have yet to finish the task [`stay_awake`] gave them. While there are some no new tasks are given,
/// whichever pool they are on: a resize then only moves [`UNTIL`].
static AWAKE: AtomicUsize = AtomicUsize::new(0);

/// Nanoseconds since the first call.
fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    u64::try_from(START.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Keeps the other threads of the current rayon pool looking for work for [`MICROS`] from now.
pub(super) fn stay_awake() {
    stay_awake_for(Duration::from_micros(MICROS));
}

/// [`stay_awake`] for `linger` from now. A later, shorter request does not cut a longer one short.
pub(crate) fn stay_awake_for(linger: Duration) {
    let nanos = u64::try_from(linger.as_nanos()).unwrap_or(u64::MAX);
    UNTIL.fetch_max(now().saturating_add(nanos), Ordering::AcqRel);
    // The calling thread, when it is one of the pool, is not kept: it is the one that has the next call to make.
    let caller = rayon::current_thread_index();
    let others = rayon::current_num_threads() - usize::from(caller.is_some());
    let idle = AWAKE.compare_exchange(0, others, Ordering::AcqRel, Ordering::Acquire);
    if others == 0 || idle.is_err() {
        return;
    }
    rayon::spawn_broadcast(move |context| {
        if Some(context.index()) != caller {
            work_until_late();
            AWAKE.fetch_sub(1, Ordering::Release);
        }
    });
}

/// Runs the work of the pool, as an idle thread of it would, until [`UNTIL`] has passed with nothing to do.
fn work_until_late() {
    let mut looks = 0;
    loop {
        if rayon::yield_now() == Some(rayon::Yield::Executed) {
            continue;
        }
        std::hint::spin_loop();
        looks += 1;
        if looks % LOOKS == 0 {
            let (time, until) = (now(), UNTIL.load(Ordering::Acquire));
            if time >= until {
                break;
            }
            // Staying longer than after a resize: let any other thread have the core.
            if until - time > MICROS * 1000 {
                std::thread::yield_now();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Waits for the threads to finish their tasks; they must, a few hundred microseconds after the last call.
    fn all_asleep() -> bool {
        let begin = Instant::now();
        while AWAKE.load(Ordering::Acquire) != 0 && begin.elapsed() < Duration::from_secs(20) {
            std::thread::sleep(Duration::from_micros(200));
        }
        AWAKE.load(Ordering::Acquire) == 0
    }

    #[test]
    fn the_threads_go_back_to_sleep_and_take_work_meanwhile() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .expect("a pool");
        // From a thread of the pool, from outside it, and many times in a row.
        pool.install(stay_awake);
        let sum: usize = pool.install(|| {
            use rayon::prelude::*;
            (0..10_000usize).into_par_iter().map(|v| v % 7).sum()
        });
        assert_eq!(sum, (0..10_000usize).map(|v| v % 7).sum());
        stay_awake();
        for _ in 0..100 {
            pool.install(stay_awake);
        }
        assert!(all_asleep());
        // A caller that asks for longer keeps them longer, and a shorter request does not cut that short.
        pool.install(|| stay_awake_for(Duration::from_millis(500)));
        pool.install(stay_awake);
        std::thread::sleep(Duration::from_millis(50));
        assert_ne!(AWAKE.load(Ordering::Acquire), 0);
        assert!(all_asleep());
        // A pool of one thread has nobody else to keep.
        let alone = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool");
        alone.install(stay_awake);
        assert!(all_asleep());
    }
}
