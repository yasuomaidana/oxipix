//! A splitter for jobs of some tens of microseconds, whose calling thread works instead of waiting.

use std::mem::MaybeUninit;

/// Calls `work(offset, piece)` on pieces of `piece_len` bytes of `out`.
///
/// With the `parallel` feature and at least `min_len` bytes, the calling thread takes pieces alongside the threads
/// of the rayon pool instead of sleeping until they wake, so a worker that is late costs next to nothing.
/// Otherwise `work` gets everything at once.
pub(super) fn for_each_piece(
    min_len: usize,
    out: &mut [MaybeUninit<u8>],
    piece_len: usize,
    work: &(dyn Fn(usize, &mut [MaybeUninit<u8>]) + Sync),
) {
    #[cfg(feature = "parallel")]
    {
        if piece_len > 0 && out.len() >= min_len {
            let pieces = std::sync::Mutex::new(out.chunks_mut(piece_len).enumerate());
            let run = || {
                loop {
                    // The lock is released before the work, so a panic in `work` does not poison it.
                    let next = pieces
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .next();
                    let Some((index, piece)) = next else { break };
                    work(index * piece_len, piece);
                }
            };
            // Returns once every helper has run, and passes a panic of any of them on.
            rayon::in_place_scope(|scope| {
                for _ in 1..rayon::current_num_threads() {
                    scope.spawn(|_| run());
                }
                run();
            });
            return;
        }
    }
    let _ = (min_len, piece_len);
    work(0, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rstest::rstest;
    use std::sync::Mutex;

    #[rstest]
    #[case(usize::MAX, 100, 7)]
    #[case(0, 100, 7)]
    #[case(0, 5, 64)]
    #[case(0, 0, 4)]
    #[case(0, 3, 0)]
    fn pieces_cover_every_byte_once_at_their_offset(
        #[case] min_len: usize,
        #[case] len: usize,
        #[case] piece_len: usize,
    ) {
        let mut out = vec![MaybeUninit::new(0u8); len];
        let seen = Mutex::new(Vec::new());
        for_each_piece(min_len, &mut out, piece_len, &|offset, piece| {
            let mut seen = seen.lock().unwrap();
            seen.extend(offset..offset + piece.len());
        });
        let mut seen = seen.into_inner().unwrap();
        seen.sort_unstable();
        assert_eq!(seen, (0..len).collect::<Vec<_>>());
    }

    // Without `parallel` there is one piece, at offset 0.
    #[cfg(feature = "parallel")]
    #[test]
    #[should_panic(expected = "piece failed")]
    fn a_panic_in_a_piece_reaches_the_caller() {
        let mut out = vec![MaybeUninit::new(0u8); 64];
        for_each_piece(0, &mut out, 8, &|offset, _| {
            assert!(offset != 32, "piece failed");
        });
    }
}
