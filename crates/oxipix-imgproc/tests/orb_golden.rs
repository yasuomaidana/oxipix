//! ORB against what `cv::ORB` of OpenCV 5.1.0 returns on this platform: every keypoint field and every
//! descriptor byte, in order, with no tolerance. See `tests/data/orb/gen_orb_golden.cpp`.

use image::{GrayImage, Luma};
use oxipix_imgproc::features::Descriptor;
use oxipix_imgproc::orb::{
    KeyPoint, OrbParams, OrbScore, descriptor_bytes, orb_compute, orb_detect,
    orb_detect_and_compute_masked,
};

mod common;
#[path = "common/pictures.rs"]
mod pictures;
use common::fnv;

/// The hashes of one keypoint and descriptor, as the generator writes them.
type Row = (String, String);

struct Case {
    name: String,
    image: GrayImage,
    mask: Option<GrayImage>,
    params: OrbParams,
    detected: Vec<Row>,
    /// What `compute` gives on the detected keypoints, when it differs from `detected`.
    computed: Option<Vec<Row>>,
}

fn case(line: &str) -> Case {
    let f: Vec<&str> = line.split(',').collect();
    let n = |i: usize| f[i].parse::<u32>().unwrap();
    let image = pictures::transform(&pictures::input(f[1], n(3), n(4), n(5)), f[2]);
    assert_eq!(format!("{:016x}", fnv(&image)), f[15], "input of {line}");
    let (w, h) = image.dimensions();
    let mask = (n(14) == 1).then(|| {
        GrayImage::from_fn(w, h, |x, y| {
            let inside = (w / 4..w / 4 + w / 2).contains(&x) && (h / 4..h / 4 + h / 2).contains(&y);
            Luma([if inside { 255 } else { 0 }])
        })
    });
    let params = OrbParams {
        n_features: n(6) as usize,
        scale_factor: f32::from_bits(u32::from_str_radix(f[7], 16).unwrap()),
        n_levels: n(8),
        edge_threshold: n(9),
        first_level: n(10),
        wta_k: 2,
        score: if n(11) == 0 {
            OrbScore::Harris
        } else {
            OrbScore::Fast
        },
        patch_size: n(12),
        fast_threshold: n(13) as u8,
    };
    Case {
        name: line.to_string(),
        image,
        mask,
        params,
        detected: Vec::new(),
        computed: None,
    }
}

fn cases(text: &str) -> Vec<Case> {
    let mut cases: Vec<Case> = Vec::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split(',').collect();
        match f[0] {
            "case" => cases.push(case(line)),
            "kp" => cases
                .last_mut()
                .unwrap()
                .detected
                .push((f[1].into(), f[2].into())),
            "computed" => cases.last_mut().unwrap().computed = Some(Vec::new()),
            _ => {
                let computed = cases.last_mut().unwrap().computed.as_mut().unwrap();
                computed.push((f[1].into(), f[2].into()));
            }
        }
    }
    cases
}

fn rows(keypoints: &[KeyPoint], descriptors: &[Descriptor]) -> Vec<Row> {
    assert_eq!(keypoints.len(), descriptors.len());
    keypoints
        .iter()
        .zip(descriptors)
        .map(|(k, d)| {
            let fields = [
                k.x.to_bits(),
                k.y.to_bits(),
                k.size.to_bits(),
                k.angle.to_bits(),
                k.response.to_bits(),
                k.octave,
            ];
            let bytes: Vec<u8> = fields.iter().flat_map(|v| v.to_le_bytes()).collect();
            (
                format!("{:016x}", fnv(&bytes)),
                format!("{:016x}", fnv(&descriptor_bytes(d))),
            )
        })
        .collect()
}

/// The first difference between what oxipix and OpenCV returned, if any.
fn difference(got: &[Row], want: &[Row]) -> Option<String> {
    let first = got.iter().zip(want).position(|(g, w)| g != w);
    let what = |i: usize| {
        let fields = if got[i].0 == want[i].0 {
            "descriptor"
        } else {
            "keypoint"
        };
        format!(
            "{fields} {i} differs ({} against {} in all)",
            got.len(),
            want.len()
        )
    };
    first.map(what).or_else(|| {
        (got.len() != want.len()).then(|| format!("{} against {}", got.len(), want.len()))
    })
}

fn check(case: &Case) -> Vec<String> {
    let (image, params) = (&case.image, &case.params);
    let mask = case.mask.as_ref();
    let (keypoints, descriptors) = orb_detect_and_compute_masked(image, mask, params).unwrap();
    let detected = rows(&keypoints, &descriptors);
    let mut bad: Vec<String> = difference(&detected, &case.detected)
        .map(|d| format!("detect_and_compute: {d}"))
        .into_iter()
        .collect();
    if mask.is_none() {
        assert_eq!(
            orb_detect(image, params).unwrap(),
            keypoints,
            "{}",
            case.name
        );
    }
    let mut given = keypoints;
    let again = orb_compute(image, &mut given, params).unwrap();
    let want = case.computed.as_ref().unwrap_or(&case.detected);
    bad.extend(difference(&rows(&given, &again), want).map(|d| format!("compute: {d}")));
    bad
}

fn golden() -> Option<&'static str> {
    if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        Some("orb_macos-arm64.csv")
    } else if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "x86_64"
    )) {
        Some("orb_linux-x86_64.csv")
    } else if cfg!(all(
        target_os = "linux",
        target_env = "gnu",
        target_arch = "aarch64"
    )) {
        Some("orb_linux-arm64.csv")
    } else {
        None
    }
}

#[test]
fn every_keypoint_and_descriptor_equals_opencv() {
    let Some(file) = golden() else {
        eprintln!("skipped: no OpenCV reference for this platform");
        return;
    };
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/orb");
    // ORB_GOLDEN names another file made by the generator, such as a random one.
    let path = std::env::var("ORB_GOLDEN").unwrap_or_else(|_| format!("{dir}/{file}"));
    let cases = cases(&std::fs::read_to_string(path).unwrap());
    assert!(cases.len() >= 40);
    let bad: Vec<String> = cases
        .iter()
        .flat_map(|c| check(c).into_iter().map(|d| format!("{}: {d}", c.name)))
        .collect();
    assert!(
        bad.is_empty(),
        "{} differences:\n{}",
        bad.len(),
        bad.join("\n")
    );
}
