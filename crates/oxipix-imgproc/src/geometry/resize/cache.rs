//! The [`Plan`]s of the latest resizes, so that resizing a stream of frames (or the levels of a pyramid, which
//! come back to the same few widths) builds each plan once.
//!
//! A plan costs about a tenth of resizing a 256 x 256 picture, and it depends only on the channel count and
//! the two widths.

use super::plan::Plan;
use std::sync::{Arc, Mutex};

/// Plans kept: more than the levels of a typical pyramid, few enough that a search is a handful of compares.
const KEPT: usize = 8;

/// `(channels, source width, target width)` and its plan, the oldest first.
type Entry = ((usize, usize, usize), Arc<Plan>);

static RECENT: Mutex<Vec<Entry>> = Mutex::new(Vec::new());

/// The plan of a `channels`-channel row of `sw` pixels resized to `dw`, built unless one of the latest
/// [`KEPT`] resizes used it.
pub(crate) fn plan(channels: usize, sw: usize, dw: usize) -> Arc<Plan> {
    let key = (channels, sw, dw);
    // A poisoned lock only means another thread panicked while holding a list that is always consistent.
    let mut recent = RECENT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some((_, plan)) = recent.iter().find(|(k, _)| *k == key) {
        return Arc::clone(plan);
    }
    let plan = Arc::new(Plan::new(channels, sw, dw));
    if recent.len() == KEPT {
        recent.remove(0);
    }
    recent.push((key, Arc::clone(&plan)));
    plan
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
}
