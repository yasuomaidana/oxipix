//! Input pictures, written once as raw bytes so that OpenCV and oxipix read identical data.

use image::{GrayImage, Luma, RgbImage, imageops};
use oxipix_imgproc::{canny, threshold};
use std::fs;
use std::path::{Path, PathBuf};

pub fn parse_size(s: &str) -> (u32, u32) {
    let (w, h) = s.split_once('x').expect("WxH");
    (w.parse().expect("width"), h.parse().expect("height"))
}

pub struct Inputs {
    dir: PathBuf,
    pub w: u32,
    pub h: u32,
}

impl Inputs {
    pub fn new(dir: &Path, w: u32, h: u32) -> Self {
        Self { dir: dir.into(), w, h }
    }
    pub fn raw(&self, name: &str) -> Vec<u8> {
        let p = self.dir.join(format!("{name}_{}x{}.raw", self.w, self.h));
        fs::read(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()))
    }
    pub fn gray(&self, name: &str) -> GrayImage {
        GrayImage::from_raw(self.w, self.h, self.raw(name)).expect("size")
    }
    pub fn rgb(&self, name: &str) -> RgbImage {
        RgbImage::from_raw(self.w, self.h, self.raw(name)).expect("size")
    }
}

/// Mirrored tiling, so that the radii of the coins stay as they are at every size.
fn tile(src: &GrayImage, w: u32, h: u32) -> GrayImage {
    let fold = |v: u32, n: u32| {
        let k = v % (2 * n);
        if k < n { k } else { 2 * n - 1 - k }
    };
    GrayImage::from_fn(w, h, |x, y| *src.get_pixel(fold(x, src.width()), fold(y, src.height())))
}

fn noise(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        })
        .collect()
}

pub fn prep(data: &Path, assets: &Path, sizes: &[String]) {
    fs::create_dir_all(data).expect("data dir");
    let open = |n: &str| image::open(assets.join(n)).expect("asset");
    let building = open("building.jpg").to_luma8();
    let blurred = imageops::blur(&building, 2.0);
    let chelsea = open("chelsea.png").to_rgb8();
    let coffee = open("coffee.png").to_rgb8();
    let logo = open("WindowsLogo.jpg").to_rgb8();
    let coins = open("coins.png").to_luma8();
    let mask = threshold::threshold_binary(&coins, threshold::otsu_level(&coins));
    for size in sizes {
        let (w, h) = parse_size(size);
        let put = |name: &str, bytes: &[u8]| {
            fs::write(data.join(format!("{name}_{size}.raw")), bytes).expect("write input");
        };
        let fit = |g: &GrayImage| {
            if g.dimensions() == (w, h) { g.clone() } else { imageops::resize(g, w, h, imageops::FilterType::Triangle) }
        };
        let fit3 = |g: &RgbImage| {
            if g.dimensions() == (w, h) { g.clone() } else { imageops::resize(g, w, h, imageops::FilterType::Triangle) }
        };
        let gray = fit(&building);
        put("gray", &gray);
        put("gray2", &fit(&blurred));
        put("edges", &canny::canny(&gray, 50.0, 150.0));
        let rgb = fit3(&chelsea);
        put("rgb", &rgb);
        put("rgb2", &fit3(&coffee));
        put("logo", &fit3(&logo));
        let rgba: Vec<u8> = rgb.pixels().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
        put("rgba", &rgba);
        put("coins", &tile(&coins, w, h));
        put("mask", &tile(&mask, w, h));
        let blobs = GrayImage::from_fn(w, h, |x, y| {
            let (cx, cy) = (x % 40, y % 40);
            let hole = (x / 40 + y / 40) % 2 == 0 && (10..20).contains(&cx) && (10..20).contains(&cy);
            Luma([if cx < 30 && cy < 30 && !hole { 255 } else { 0 }])
        });
        put("blobs", &blobs);
        let dense: Vec<u8> = noise((w * h) as usize, 1).iter().map(|&v| if v > 127 { 255 } else { 0 }).collect();
        put("dense", &dense);
    }
}
