//! Keeps threads of the rayon pool awake for a moment after a short kernel, for the next call.
//!
//! A rayon thread that finds no work yields a few dozen times and goes to sleep, within tens of microseconds; waking
//! it takes as long again, and the resize of a small picture is over by then. OpenCV's threads (TBB in the Homebrew
//! build, its own pool on Linux) and the Apple pool of this crate keep looking for work for a while instead.
//! [`stay_awake`] gives the threads of the rayon pool the same habit: each gets a task that runs whatever work the
//! pool has, and ends once no call has asked for it for [`MICROS`]. [`keep_awake`] does it for a few threads only.
//!
//! The price is processor time: a thread that is kept spins for up to [`MICROS`] after the last call, then sleeps
//! as it did before. Nothing is kept for longer, and no thread is created.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// How long the threads stay awake after a call, in microseconds: as long as the Apple pool spins before it parks.
const MICROS: u64 = 300;

/// Looks for work this many times between two looks at the clock.
const LOOKS: u32 = 16;

/// When the threads may go to sleep, in nanoseconds on the clock of [`now`].
static UNTIL: AtomicU64 = AtomicU64::new(0);

/// Threads that have yet to finish the task [`stay_awake`] gave them. While there are some no new tasks are given,
/// whichever pool they are on: a call then only moves [`UNTIL`].
static AWAKE: AtomicUsize = AtomicUsize::new(0);

/// Nanoseconds since the first call.
fn now() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    u64::try_from(START.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// Keeps the other threads of the current rayon pool looking for work for [`MICROS`] from now.
#[cfg_attr(
    not(all(not(feature = "apple-pool"), target_vendor = "apple")),
    allow(dead_code)
)]
pub(super) fn stay_awake() {
    UNTIL.store(now().saturating_add(MICROS * 1000), Ordering::Release);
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

/// Keeps up to `most` other threads of the current rayon pool looking for work for [`MICROS`] from now.
///
/// For the small warps on x86_64. There a processor that has been idle for a millisecond or two is in a sleep
/// state it takes more than 100 µs to leave, where 15 µs wake a thread that has just stopped; OpenCV's threads look
/// for work for about a millisecond after a call, so a call every 2 ms finds them awake. On a hosted Xeon 6975P-C
/// `remap` into 451x300 called every 2 ms took 155 µs without this and 122 µs with it, against 132 µs for OpenCV;
/// a call that comes within 1 ms of the last, or later than 3 ms after it, takes the same time either way.
#[cfg_attr(
    not(all(target_arch = "x86_64", any(test, not(target_vendor = "apple")))),
    allow(dead_code)
)]
pub(super) fn keep_awake(most: usize) {
    UNTIL.store(now().saturating_add(MICROS * 1000), Ordering::Release);
    let caller = rayon::current_thread_index();
    let others = (rayon::current_num_threads() - usize::from(caller.is_some())).min(most);
    let idle = AWAKE.compare_exchange(0, others, Ordering::AcqRel, Ordering::Acquire);
    if others == 0 || idle.is_err() {
        return;
    }
    for _ in 0..others {
        rayon::spawn(move || {
            // The caller has the next call to make: if it took the task itself, nobody is kept for it.
            if rayon::current_thread_index() != caller {
                work_until_late();
            }
            AWAKE.fetch_sub(1, Ordering::Release);
        });
    }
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
        if looks % LOOKS == 0 && now() >= UNTIL.load(Ordering::Acquire) {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// One test at a time: they share the count of the threads that are awake.
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());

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
        let _alone = ALONE.lock().expect("no test failed with it");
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
        // A pool of one thread has nobody else to keep.
        let alone = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool");
        alone.install(stay_awake);
        assert!(all_asleep());
    }

    #[test]
    fn a_few_threads_are_kept_and_go_back_to_sleep() {
        let _alone = ALONE.lock().expect("no test failed with it");
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .expect("a pool");
        assert!(all_asleep());
        // From a thread of the pool, which may take one of the tasks itself, and from outside any pool.
        for _ in 0..100 {
            pool.install(|| {
                keep_awake(2);
                // The caller looks for work, as it does when it waits for the bands of its next call.
                while rayon::yield_local() == Some(rayon::Yield::Executed) {}
            });
        }
        assert!(all_asleep());
        keep_awake(1);
        let sum: usize = pool.install(|| {
            use rayon::prelude::*;
            (0..10_000usize).into_par_iter().map(|v| v % 7).sum()
        });
        assert_eq!(sum, (0..10_000usize).map(|v| v % 7).sum());
        assert!(all_asleep());
        // Nobody to keep: no other thread, or none asked for.
        let alone = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("a pool");
        alone.install(|| keep_awake(3));
        keep_awake(0);
        assert!(all_asleep());
    }
}
