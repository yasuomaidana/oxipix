//! The sampling pattern of patch sizes other than 31: points drawn from `cv::RNG` with a fixed seed.

/// The first `count` points of a patch of side `patch_size`.
pub(super) fn pattern(patch_size: u32, count: usize) -> Vec<(i32, i32)> {
    let half = (patch_size / 2) as i32;
    let mut state = 0x3498_5739u64;
    let mut uniform = || {
        state = u64::from(state as u32) * 4_164_903_690 + (state >> 32);
        (state as u32 % (2 * half + 1) as u32) as i32 - half
    };
    (0..count)
        .map(|_| {
            let x = uniform();
            (x, uniform())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pattern_is_fixed_and_stays_inside_the_patch() {
        let points = pattern(25, 512);
        assert_eq!(points, pattern(25, 512));
        assert!(points.iter().all(|(x, y)| x.abs() <= 12 && y.abs() <= 12));
        assert!(points.iter().any(|(x, _)| *x == -12));
        assert!(points.iter().any(|(x, _)| *x == 12));
    }
}
