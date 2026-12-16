//! Hysteresis: the flood from the strong pixels through the weak ones.

use super::{STRONG, WEAK};

/// Pixels looked at together when searching for strong ones: most groups have none.
const GROUP: usize = 32;

/// Indices of the [`STRONG`] pixels of `state`, plus `offset`.
pub(super) fn strong(state: &[u8], offset: usize) -> Vec<usize> {
    let mut found = Vec::new();
    for (k, group) in state.chunks(GROUP).enumerate() {
        if group.iter().fold(false, |any, s| any | (*s == STRONG)) {
            let at = offset + k * GROUP;
            found.extend(
                (0..group.len())
                    .filter(|&i| group[i] == STRONG)
                    .map(|i| at + i),
            );
        }
    }
    found
}

/// Promotes every [`WEAK`] pixel connected (8 neighbours) to one of `stack` through other weak pixels.
///
/// The border pixels of the picture are never candidates, so a neighbour index that wraps to another row finds
/// nothing to promote.
pub(super) fn flood(state: &mut [u8], width: usize, mut stack: Vec<usize>) {
    let w = width as isize;
    while let Some(i) = stack.pop() {
        for offset in [-1, 1, -w, w, -w - 1, -w + 1, w - 1, w + 1] {
            let n = i.wrapping_add_signed(offset);
            if state.get(n) == Some(&WEAK) {
                state[n] = STRONG;
                stack.push(n);
            }
        }
    }
}
