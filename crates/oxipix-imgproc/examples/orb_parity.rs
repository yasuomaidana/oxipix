//! Compares oxipix ORB with a dump of OpenCV's, made by `orb_dump.cpp` next to this file.
//!
//! `cargo run -p oxipix-imgproc --example orb_parity -- picture.png dump.csv`
//!
//! The picture is turned to grey by the `image` crate, whose JPEG decoder is not OpenCV's: give both sides a
//! grey PNG for a byte-exact comparison.

use oxipix_imgproc::orb::{OrbParams, descriptor_bytes, orb_detect_and_compute};
use std::process::ExitCode;

/// The two halves of a line of the dump: the keypoint fields and the descriptor.
fn rows(image: &str) -> Result<Vec<String>, Box<dyn std::error::Error>> {
    let image = image::open(image)?.into_luma8();
    let (keypoints, descriptors) = orb_detect_and_compute(&image, &OrbParams::default())?;
    Ok(keypoints
        .iter()
        .zip(&descriptors)
        .map(|(k, d)| {
            let fields = [k.x, k.y, k.size, k.angle, k.response].map(f32::to_bits);
            let fields: String = fields.iter().map(|v| format!("{v:08x},")).collect();
            let descriptor: String = descriptor_bytes(d)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            format!("{fields}{},{descriptor}", k.octave)
        })
        .collect())
}

fn main() -> Result<ExitCode, Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let [picture, dump] = arguments.as_slice() else {
        return Err("usage: orb_parity <picture> <dump made by orb_dump.cpp>".into());
    };
    let (ours, theirs) = (rows(picture)?, std::fs::read_to_string(dump)?);
    let theirs: Vec<&str> = theirs.lines().collect();
    let split = |line: &str| {
        line.rsplit_once(',')
            .map_or((String::new(), String::new()), |(a, b)| {
                (a.into(), b.into())
            })
    };
    let same = |part: fn((String, String)) -> String| {
        ours.iter()
            .zip(&theirs)
            .filter(|(a, b)| part(split(a)) == part(split(b)))
            .count()
    };
    let (keypoints, descriptors) = (same(|p| p.0), same(|p| p.1));
    println!("keypoints: oxipix {}, OpenCV {}", ours.len(), theirs.len());
    println!("equal keypoints: {keypoints}; equal descriptors: {descriptors}");
    let all = ours.len() == theirs.len() && keypoints == ours.len() && descriptors == ours.len();
    Ok(if all {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
