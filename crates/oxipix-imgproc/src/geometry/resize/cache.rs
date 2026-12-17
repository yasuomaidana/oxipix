//! The setups of the latest resizes, so that resizing a stream of frames (or the levels of a pyramid, which come
//! back to the same few sizes) builds each once: the [`Plan`] of the Kleidi kernels, the taps and gather windows of
//! the generic and the exact ones.
//!
//! A plan costs about a tenth of resizing a 256 x 256 picture, and it depends only on the channel count and
//! the widths; the taps of a small resize cost as much as the resize itself.

use super::{exact, generic, plan::Plan};
use std::sync::{Arc, Mutex};

/// Setups kept: more than the levels of a typical pyramid, few enough that a search is a handful of compares.
const KEPT: usize = 8;

/// What a setup depends on: the channel count, the source size and the destination size.
type Key = (usize, [usize; 4]);

/// The latest setups of one kind, the oldest first.
pub(crate) struct Recent<V>(Mutex<Vec<(Key, Arc<V>)>>);

impl<V> Recent<V> {
    const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    /// The setup for `key`, built with `build` unless one of the latest [`KEPT`] resizes used it.
    fn get(&self, key: Key, build: impl FnOnce() -> V) -> Arc<V> {
        // A poisoned lock only means another thread panicked while holding a list that is always consistent.
        let mut recent = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, found)) = recent.iter().find(|(k, _)| *k == key) {
            return Arc::clone(found);
        }
        let made = Arc::new(build());
        if recent.len() == KEPT {
            recent.remove(0);
        }
        recent.push((key, Arc::clone(&made)));
        made
    }
}

static PLANS: Recent<Plan> = Recent::new();
static GENERIC: Recent<generic::Setup> = Recent::new();
static EXACT: Recent<exact::Setup> = Recent::new();

/// The plan of a `channels`-channel row of `sw` pixels resized to `dw`.
pub(crate) fn plan(channels: usize, sw: usize, dw: usize) -> Arc<Plan> {
    PLANS.get((channels, [sw, 0, dw, 0]), || Plan::new(channels, sw, dw))
}

/// The setup of the generic kernel for a resize of `channels`-channel pictures from `s` to `d`.
pub(crate) fn generic(channels: usize, s: super::Size, d: super::Size) -> Arc<generic::Setup> {
    let key = (channels, [s.width, s.height, d.width, d.height]);
    GENERIC.get(key, || generic::Setup::new(channels, s, d))
}

/// The setup of the exact kernel for a resize of `channels`-channel pictures from `s` to `d`.
pub(crate) fn exact(channels: usize, s: super::Size, d: super::Size) -> Arc<exact::Setup> {
    let key = (channels, [s.width, s.height, d.width, d.height]);
    EXACT.get(key, || exact::Setup::new(channels, s, d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plan_is_shared_until_enough_others_push_it_out() {
        let first = plan(1, 100, 37);
        assert!(Arc::ptr_eq(&first, &plan(1, 100, 37)));
        for dw in 0..KEPT {
            plan(1, 100, 50 + dw);
        }
        let again = plan(1, 100, 37);
        assert!(!Arc::ptr_eq(&first, &again));
        assert_eq!(first.segments.len(), again.segments.len());
    }

    #[test]
    fn setups_are_shared_per_size_and_channel_count() {
        let size = |width, height| super::super::Size { width, height };
        let (a, b) = (size(40, 30), size(23, 17));
        assert!(Arc::ptr_eq(&generic(1, a, b), &generic(1, a, b)));
        assert!(!Arc::ptr_eq(&generic(1, a, b), &generic(3, a, b)));
        assert!(Arc::ptr_eq(&exact(3, a, b), &exact(3, a, b)));
        assert!(!Arc::ptr_eq(&exact(3, a, b), &exact(3, b, a)));
    }
}
