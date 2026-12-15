//! The blur ORB runs on its pyramid levels, against OpenCV's on every platform it has a reference for. Both
//! roundings are checked wherever the test runs.

use oxipix_imgproc::orb::blur_with;
use rstest::rstest;

mod common;
#[path = "common/pictures.rs"]
#[allow(dead_code)]
mod pictures;
use common::fnv;

#[rstest]
#[case("blur_macos-arm64.csv", true)]
#[case("blur_linux-arm64.csv", true)]
#[case("blur_linux-x86_64.csv", true)]
#[case("blur_linux-x86_64-sse.csv", false)]
fn the_blur_is_opencvs(#[case] file: &str, #[case] fused: bool) {
    let path = format!("{}/tests/data/orb/{file}", env!("CARGO_MANIFEST_DIR"));
    let text = std::fs::read_to_string(path).unwrap();
    for line in text.lines() {
        let f: Vec<&str> = line.split(',').collect();
        let n = |i: usize| f[i].parse::<u32>().unwrap();
        let image = pictures::input(f[1], n(2), n(3), n(4));
        let got = format!("{:016x}", fnv(&blur_with(&image, fused)));
        assert_eq!(got, f[5], "{line}");
    }
}
