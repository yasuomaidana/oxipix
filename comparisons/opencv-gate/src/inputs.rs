//! Input pictures, written once as raw bytes so that OpenCV and oxipix read identical data.

use crate::page;
use image::{GrayImage, ImageBuffer, Luma, Pixel, RgbImage, RgbaImage, imageops};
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
        Self {
            dir: dir.into(),
            w,
            h,
        }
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
    pub fn rgba(&self, name: &str) -> RgbaImage {
        RgbaImage::from_raw(self.w, self.h, self.raw(name)).expect("size")
    }
}

/// Mirrored tiling, so that the radii of the coins stay as they are at every size.
fn tile(src: &GrayImage, w: u32, h: u32) -> GrayImage {
    let fold = |v: u32, n: u32| {
        let k = v % (2 * n);
        if k < n { k } else { 2 * n - 1 - k }
    };
    GrayImage::from_fn(w, h, |x, y| {
        *src.get_pixel(fold(x, src.width()), fold(y, src.height()))
    })
}

pub fn noise(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        })
        .collect()
}

struct Sources {
    building: GrayImage,
    blurred: GrayImage,
    chelsea: RgbImage,
    coffee: RgbImage,
    logo: RgbImage,
    coins: GrayImage,
    mask: GrayImage,
}

impl Sources {
    fn open(assets: &Path) -> Self {
        let open = |n: &str| image::open(assets.join(n)).expect("asset");
        let building = open("building.jpg").to_luma8();
        let coins = open("coins.png").to_luma8();
        Self {
            blurred: imageops::blur(&building, 2.0),
            building,
            chelsea: open("chelsea.png").to_rgb8(),
            coffee: open("coffee.png").to_rgb8(),
            logo: open("WindowsLogo.jpg").to_rgb8(),
            mask: threshold::threshold_binary(&coins, threshold::otsu_level(&coins)),
            coins,
        }
    }
}

fn fit<P>(g: &ImageBuffer<P, Vec<u8>>, w: u32, h: u32) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8> + 'static,
{
    if g.dimensions() == (w, h) {
        g.clone()
    } else {
        imageops::resize(g, w, h, imageops::FilterType::Triangle)
    }
}

/// Synthetic binary pictures: squares with holes, and dense noise.
fn synthetic(w: u32, h: u32) -> (GrayImage, Vec<u8>) {
    let blobs = GrayImage::from_fn(w, h, |x, y| {
        let (cx, cy) = (x % 40, y % 40);
        let hole = (x / 40 + y / 40) % 2 == 0 && (10..20).contains(&cx) && (10..20).contains(&cy);
        Luma([if cx < 30 && cy < 30 && !hole { 255 } else { 0 }])
    });
    let dense = noise((w * h) as usize, 1)
        .iter()
        .map(|&v| if v > 127 { 255 } else { 0 })
        .collect();
    (blobs, dense)
}

fn write_size(data: &Path, src: &Sources, size: &str) {
    let (w, h) = parse_size(size);
    let put = |name: &str, bytes: &[u8]| {
        fs::write(data.join(format!("{name}_{size}.raw")), bytes).expect("write input");
    };
    let gray = fit(&src.building, w, h);
    put("gray", &gray);
    put("gray2", &fit(&src.blurred, w, h));
    put("edges", &canny::canny(&gray, 50.0, 150.0));
    let rgb = fit(&src.chelsea, w, h);
    put("rgb", &rgb);
    put("rgb2", &fit(&src.coffee, w, h));
    put("logo", &fit(&src.logo, w, h));
    let rgba: Vec<u8> = rgb.pixels().flat_map(|p| [p[0], p[1], p[2], 255]).collect();
    put("rgba", &rgba);
    put("coins", &tile(&src.coins, w, h));
    put("mask", &tile(&src.mask, w, h));
    let (blobs, dense) = synthetic(w, h);
    put("blobs", &blobs);
    put("dense", &dense);
    for (name, bytes) in page::inputs(w, h) {
        put(name, &bytes);
    }
}

pub fn prep(data: &Path, assets: &Path, sizes: &[String]) {
    fs::create_dir_all(data).expect("data dir");
    let src = Sources::open(assets);
    for size in sizes {
        write_size(data, &src, size);
    }
}
