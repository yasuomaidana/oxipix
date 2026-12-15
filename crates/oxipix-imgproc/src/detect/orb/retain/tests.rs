//! `retainBest` against the order OpenCV leaves with each standard library.

use super::*;
use rstest::rstest;

/// The keypoint `i` of a list, told apart from the others by its octave.
fn keypoint(i: usize, response: u32) -> KeyPoint {
    KeyPoint {
        x: 0.0,
        y: 0.0,
        size: 1.0,
        angle: -1.0,
        response: response as f32,
        octave: i as u32,
    }
}

fn mix32(mut z: u32) -> u32 {
    z ^= z >> 16;
    z = z.wrapping_mul(0x7feb_352d);
    z ^= z >> 15;
    z = z.wrapping_mul(0x846c_a68b);
    z ^ (z >> 16)
}

fn hash(keypoints: &[KeyPoint]) -> u64 {
    keypoints
        .iter()
        .flat_map(|k| k.octave.to_le_bytes())
        .fold(0xcbf2_9ce4_8422_2325, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// The responses, how many to keep, how many OpenCV kept and the hash of their order, of one golden line.
fn case(line: &str) -> (Vec<u32>, usize, usize, u64) {
    let f: Vec<&str> = line.split(',').collect();
    let n = |i: usize| f[i].parse::<u32>().unwrap();
    let order = |i: usize| u64::from_str_radix(f[i], 16).unwrap();
    if f[0] == "random" {
        let responses = (0..n(2))
            .map(|i| mix32(n(1).wrapping_add(i.wrapping_mul(0x9e37_79b9))) % n(4))
            .collect();
        (responses, n(3) as usize, n(5) as usize, order(6))
    } else {
        let responses = f[4].split(';').map(|r| r.parse().unwrap()).collect();
        (responses, n(1) as usize, n(2) as usize, order(3))
    }
}

/// Both standard libraries against their own goldens, whichever platform runs the test.
#[rstest]
#[case("retain_macos-arm64.csv", libcxx::nth_element)]
#[case("retain_linux-x86_64.csv", libstdcxx::nth_element)]
#[case("retain_linux-arm64.csv", libstdcxx::nth_element)]
fn the_order_is_opencvs(#[case] file: &str, #[case] nth_element: fn(&mut [KeyPoint], usize)) {
    let path = format!("{}/tests/data/orb/{file}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(path).unwrap();
    let bad: Vec<String> = text
        .lines()
        .filter(|line| {
            let (responses, keep, kept, order) = case(line);
            let mut list: Vec<KeyPoint> = responses
                .iter()
                .enumerate()
                .map(|(i, r)| keypoint(i, *r))
                .collect();
            best_with(&mut list, keep, nth_element);
            list.len() != kept || hash(&list) != order
        })
        .map(|line| line.chars().take(80).collect())
        .collect();
    assert!(
        bad.is_empty(),
        "{} differ: {:?}",
        bad.len(),
        &bad[..bad.len().min(5)]
    );
}

#[rstest]
#[case(libcxx::nth_element)]
#[case(libstdcxx::nth_element)]
fn the_nth_strongest_lands_in_place(#[case] nth_element: fn(&mut [KeyPoint], usize)) {
    for len in 1..200usize {
        let mut list: Vec<KeyPoint> = (0..len)
            .map(|i| keypoint(i, mix32((len * 1000 + i) as u32) % 7))
            .collect();
        let nth = len / 3;
        let mut sorted: Vec<f32> = list.iter().map(|k| k.response).collect();
        sorted.sort_by(|a, b| b.total_cmp(a));
        nth_element(&mut list, nth);
        assert_eq!(list[nth].response, sorted[nth], "{len}");
    }
}

#[test]
fn borders_remove_keypoints() {
    let at = |x: f32, y: f32| KeyPoint {
        x,
        y,
        ..keypoint(0, 0)
    };
    let mut list = vec![at(5.0, 5.0), at(4.0, 5.0), at(14.0, 14.0), at(15.0, 5.0)];
    inside_level(&mut list, (20, 20), 0);
    assert_eq!(list.len(), 4);
    inside_level(&mut list, (20, 20), 5);
    assert_eq!(list, [at(5.0, 5.0), at(14.0, 14.0)]);
    inside_level(&mut list, (10, 20), 5);
    assert!(list.is_empty());
}
