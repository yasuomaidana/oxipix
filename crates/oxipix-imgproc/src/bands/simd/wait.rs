//! How the threads of the Apple pool wait: for the next call, and for each other.

#[cfg(test)]
use super::get_pool;
use super::{Ordering, PoisonError, Pool};
use std::time::Duration;

/// How long an idle worker looks for the next call before it parks, unless a call asked for longer.
pub(in crate::bands) const SPIN: Duration = Duration::from_micros(300);

impl Pool {
    /// Sleeps until there is a call after `seen`.
    fn park(&self, seen: usize) {
        self.sleepers.fetch_add(1, Ordering::SeqCst);
        let mut g = self
            .park_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while self.epoch.0.load(Ordering::SeqCst) == seen {
            g = self.park_cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        self.sleepers.fetch_sub(1, Ordering::Relaxed);
    }

    /// What an idle worker that has seen call `seen` does after `idle` without another one: it parks once the
    /// `linger` of that call is over. Past [`SPIN`] it lets any other thread have the core between looks.
    pub(super) fn rest(&self, seen: usize, idle: Duration, linger: Duration) {
        if idle >= linger {
            self.park(seen);
        } else if idle >= SPIN {
            std::thread::yield_now();
        }
    }
}

pub(super) fn spin_while(mut cond: impl FnMut() -> bool) {
    while cond() {
        std::hint::spin_loop();
    }
}

/// Workers that are parked, or about to be.
#[cfg(test)]
pub(in crate::bands) fn sleeping_workers() -> usize {
    get_pool().sleepers.load(Ordering::SeqCst)
}
