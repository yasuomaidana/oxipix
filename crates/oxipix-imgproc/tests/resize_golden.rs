//! `resize` against hashes of OpenCV 5.1.0 output on pseudo-random pictures.
//!
//! Each line of a CSV under `tests/data/` is `mode,cn,sw,sh,dw,dh,seed,src_fnv1a64,out_fnv1a64`: the mode is
//! `portable`, `kleidi` or `exact` (`INTER_LINEAR_EXACT`), the source is the `noise(w, h, cn, seed)` picture of the golden generators and the
//! hashes are FNV-1a 64 over the interleaved bytes. To add goldens (for example from an x86_64 build of
//! OpenCV), drop another `resize_*.csv` file next to these; nothing else changes. Set `OXIPIX_RESIZE_CSV` to a
//! file to check a larger local corpus as well.

use image::{ImageBuffer, Luma, LumaA, Rgb, Rgba};
use oxipix_imgproc::geometry::resize::{ResizeCompat, resize};
use std::fs;

mod common;
use common::{fnv, noise};

/// Resizes the raw interleaved picture `data` (`cn` channels) and returns the output bytes.
fn run(
    data: Vec<u8>,
    cn: usize,
    (sw, sh): (u32, u32),
    (dw, dh): (u32, u32),
    c: ResizeCompat,
) -> Vec<u8> {
    macro_rules! go {
        ($p:ident) => {{
            let image = ImageBuffer::<$p<u8>, _>::from_raw(sw, sh, data).unwrap();
            resize(&image, dw, dh, c).into_raw()
        }};
    }
    match cn {
        1 => go!(Luma),
        2 => go!(LumaA),
        3 => go!(Rgb),
        _ => go!(Rgba),
    }
}

/// Checks every line of `text`; returns the number of lines checked and the mismatches.
fn check(text: &str) -> (usize, Vec<String>) {
    let mut checked = 0;
    let mut bad = Vec::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let f: Vec<&str> = line.split(',').collect();
        let n = |i: usize| f[i].parse::<usize>().unwrap();
        let compat = match f[0] {
            "portable" => ResizeCompat::Portable,
            "exact" => ResizeCompat::Exact,
            _ => ResizeCompat::KleidiCv,
        };
        let (cn, sw, sh, dw, dh) = (n(1), n(2), n(3), n(4), n(5));
        let data = noise(sw, sh, cn, f[6].parse().unwrap());
        assert_eq!(format!("{:016x}", fnv(&data)), f[7], "source of {line}");
        let out = run(
            data,
            cn,
            (sw as u32, sh as u32),
            (dw as u32, dh as u32),
            compat,
        );
        let hash = format!("{:016x}", fnv(&out));
        checked += 1;
        if hash != f[8] {
            bad.push(line.to_string());
        }
    }
    (checked, bad)
}

#[test]
fn every_golden_file_is_reproduced_exactly() {
    let mut total = 0;
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data");
    let mut files: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "csv"))
        .collect();
    files.extend(std::env::var_os("OXIPIX_RESIZE_CSV").map(Into::into));
    for path in files {
        let (checked, bad) = check(&fs::read_to_string(&path).unwrap());
        total += checked;
        assert!(
            bad.is_empty(),
            "{}: {} of {checked} differ, first: {:?}",
            path.display(),
            bad.len(),
            &bad[..bad.len().min(5)]
        );
    }
    assert!(total >= 63 + 1232);
}
