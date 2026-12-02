//! Lens distortion removal (`undistort`, `initUndistortRectifyMap` + `remap`).
//!
//! For every pixel of the corrected picture the position it came from in the distorted picture is computed
//! with OpenCV's model (radial `k1 k2 k3`, tangential `p1 p2`) and sampled bilinearly. Positions outside
//! the picture give black, and transparent black for pictures with an alpha channel, as `cv::undistort`
//! does by default. Each row of the map is computed into two scratch rows (a loop without branches that the
//! compiler vectorises) and then gathered with a channel count known at compile time, so no full-size map is
//! allocated; the rows run in parallel with the `parallel` feature.

use crate::imgproc::rows::for_each_band;
use image::{ImageBuffer, Pixel};

/// Pinhole camera: focal lengths and principal point, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Intrinsics {
    /// Focal length along x.
    pub fx: f32,
    /// Focal length along y.
    pub fy: f32,
    /// Principal point x (column), usually half the width.
    pub cx: f32,
    /// Principal point y (row), usually half the height.
    pub cy: f32,
}

impl Intrinsics {
    /// Intrinsics for a picture of `width` x `height` pixels seen with the horizontal field of view
    /// `fov_rad`, with square pixels and the principal point in the centre.
    ///
    /// # Examples
    ///
    /// ```
    /// use oxipix::imgproc::undistort::Intrinsics;
    ///
    /// let k = Intrinsics::from_fov(200, 100, std::f32::consts::FRAC_PI_2);
    /// assert!((k.fx - 100.0).abs() < 1e-3 && k.fx == k.fy);
    /// assert_eq!((k.cx, k.cy), (100.0, 50.0));
    /// ```
    #[must_use]
    pub fn from_fov(width: u32, height: u32, fov_rad: f32) -> Self {
        let cx = width as f32 * 0.5;
        let fx = cx / (fov_rad * 0.5).tan().max(1e-12);
        Self {
            fx,
            fy: fx,
            cx,
            cy: height as f32 * 0.5,
        }
    }
}

/// Lens distortion coefficients in OpenCV's order: radial `k1`, `k2`, `k3` and tangential `p1`, `p2`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Distortion {
    /// First radial coefficient; positive bulges the picture outwards (barrel).
    pub k1: f32,
    /// Second radial coefficient.
    pub k2: f32,
    /// First tangential coefficient.
    pub p1: f32,
    /// Second tangential coefficient.
    pub p2: f32,
    /// Third radial coefficient.
    pub k3: f32,
}

impl Distortion {
    /// Purely radial distortion with the single coefficient `k1`.
    #[must_use]
    pub const fn barrel(k1: f32) -> Self {
        Self {
            k1,
            k2: 0.0,
            p1: 0.0,
            p2: 0.0,
            k3: 0.0,
        }
    }

    /// Where the point `(x, y)` of the ideal (undistorted) normalised image plane lands in the distorted
    /// one.
    ///
    /// # Examples
    ///
    /// ```
    /// use oxipix::imgproc::undistort::Distortion;
    ///
    /// let (x, y) = Distortion::barrel(0.1).distort(0.5, 0.0);
    /// assert!((x - 0.5 * (1.0 + 0.1 * 0.25)).abs() < 1e-6 && y == 0.0);
    /// ```
    #[must_use]
    pub fn distort(&self, x: f32, y: f32) -> (f32, f32) {
        let (xx, yy, xy) = (x * x, y * y, x * y);
        let r2 = xx + yy;
        let radial = 1.0 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3));
        (
            x * radial + 2.0 * self.p1 * xy + self.p2 * (r2 + 2.0 * xx),
            y * radial + self.p1 * (r2 + 2.0 * yy) + 2.0 * self.p2 * xy,
        )
    }
}

/// Source position `(u, v)` of every pixel of row `y` of the corrected picture, written to `us` and `vs`.
fn source_row(k: &Intrinsics, d: &Distortion, y: usize, us: &mut [f32], vs: &mut [f32]) {
    let (inv_fx, inv_fy) = (k.fx.recip(), k.fy.recip());
    let yn = (y as f32 - k.cy) * inv_fy;
    for (x, (u, v)) in us.iter_mut().zip(vs.iter_mut()).enumerate() {
        let (xd, yd) = d.distort((x as f32 - k.cx) * inv_fx, yn);
        *u = xd * k.fx + k.cx;
        *v = yd * k.fy + k.cy;
    }
}

/// The `C` channels of the pixel `(x, y)` of a picture `w` pixels wide.
#[inline(always)]
fn tap<const C: usize>(src: &[u8], w: usize, x: usize, y: usize) -> [f32; C] {
    let at = (y * w + x) * C;
    let px: &[u8; C] = src[at..at + C].try_into().expect("C bytes");
    px.map(f32::from)
}

/// Writes the bilinear samples at `(us[i], vs[i])` to the pixels of `out_row`; positions outside the
/// `w` x `h` picture leave the pixel as it is (zero).
fn gather_row<const C: usize>(
    src: &[u8],
    (w, h): (usize, usize),
    (us, vs): (&[f32], &[f32]),
    out_row: &mut [u8],
) {
    let (u_max, v_max) = ((w - 1) as f32, (h - 1) as f32);
    for ((out, &u), &v) in out_row.as_chunks_mut::<C>().0.iter_mut().zip(us).zip(vs) {
        if !(u >= 0.0 && v >= 0.0 && u <= u_max && v <= v_max) {
            continue;
        }
        let (x0, y0) = (u as usize, v as usize);
        let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
        let (fx, fy) = (u - x0 as f32, v - y0 as f32);
        let (a, b) = (tap::<C>(src, w, x0, y0), tap::<C>(src, w, x1, y0));
        let (c, d) = (tap::<C>(src, w, x0, y1), tap::<C>(src, w, x1, y1));
        for i in 0..C {
            let top = a[i] + (b[i] - a[i]) * fx;
            let bottom = c[i] + (d[i] - c[i]) * fx;
            out[i] = (top + (bottom - top) * fy + 0.5) as u8;
        }
    }
}

/// Fills `out` (`w * h * C` bytes) with the corrected picture of `src`.
fn correct<const C: usize>(
    src: &[u8],
    (w, h): (usize, usize),
    (k, d): (&Intrinsics, &Distortion),
    out: &mut [u8],
) {
    for_each_band(out, w * C, |first, band| {
        let (mut us, mut vs) = (vec![0.0f32; w], vec![0.0f32; w]);
        for (i, row) in band.chunks_exact_mut(w * C).enumerate() {
            source_row(k, d, first + i, &mut us, &mut vs);
            gather_row::<C>(src, (w, h), (&us, &vs), row);
        }
    });
}

/// [`correct`] for a channel count only known at run time (1 to 4); one copy of the dispatch, so it is
/// shared by every pixel type.
fn correct_any(
    channels: usize,
    src: &[u8],
    size: (usize, usize),
    model: (&Intrinsics, &Distortion),
    out: &mut [u8],
) {
    type Corrector = fn(&[u8], (usize, usize), (&Intrinsics, &Distortion), &mut [u8]);
    const BY_CHANNELS: [Corrector; 4] = [correct::<1>, correct::<2>, correct::<3>, correct::<4>];
    BY_CHANNELS[channels.clamp(1, 4) - 1](src, size, model, out);
}

/// Removes the lens distortion `distortion` of a camera with `intrinsics` from `image`; the result has the
/// size of the input and keeps the same camera matrix.
///
/// Grey, grey with alpha, RGB and RGBA pictures are supported. As with `cv::remap` and a constant border,
/// the corrected picture is black (transparent for alpha) where it would need pixels from outside the input;
/// unlike OpenCV the one-pixel band just outside the input is black as well instead of fading out.
///
/// # Examples
///
/// ```
/// use image::{GrayImage, Luma};
/// use oxipix::imgproc::undistort::{undistort, Distortion, Intrinsics};
///
/// let img = GrayImage::from_fn(64, 48, |x, y| Luma([(x * 3 + y) as u8]));
/// let k = Intrinsics::from_fov(64, 48, 1.1);
/// let flat = undistort(&img, &k, &Distortion::default());
/// assert_eq!(flat.dimensions(), (64, 48));
///
/// let fixed = undistort(&img, &k, &Distortion::barrel(0.15));
/// assert_eq!(fixed.get_pixel(32, 24), img.get_pixel(32, 24)); // the centre does not move
/// ```
#[must_use]
pub fn undistort<P>(
    image: &ImageBuffer<P, Vec<u8>>,
    intrinsics: &Intrinsics,
    distortion: &Distortion,
) -> ImageBuffer<P, Vec<u8>>
where
    P: Pixel<Subpixel = u8>,
{
    let (w, h) = image.dimensions();
    let size = (w as usize, h as usize);
    let mut out = vec![0u8; size.0 * size.1 * usize::from(P::CHANNEL_COUNT)];
    if size.0 > 0 && size.1 > 0 {
        let (src, model) = (image.as_raw().as_slice(), (intrinsics, distortion));
        correct_any(usize::from(P::CHANNEL_COUNT), src, size, model, &mut out);
    }
    ImageBuffer::from_raw(w, h, out).expect("one value per channel and pixel")
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma, Rgba, RgbaImage};
    use rstest::rstest;

    /// The point `(x, y)` moved through the model, in `f64` and straight from the formulas.
    fn reference(d: &Distortion, x: f64, y: f64) -> (f64, f64) {
        let r2 = x * x + y * y;
        let radial =
            1.0 + f64::from(d.k1) * r2 + f64::from(d.k2) * r2 * r2 + f64::from(d.k3) * r2 * r2 * r2;
        let (p1, p2) = (f64::from(d.p1), f64::from(d.p2));
        (
            x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
            y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y,
        )
    }

    #[rstest]
    #[case::none(Distortion::default())]
    #[case::barrel(Distortion::barrel(0.15))]
    #[case::pincushion(Distortion::barrel(-0.2))]
    #[case::all(Distortion { k1: 0.1, k2: -0.05, p1: 0.01, p2: -0.02, k3: 0.02 })]
    fn distort_follows_the_opencv_model(#[case] d: Distortion) {
        for (x, y) in [(0.0, 0.0), (0.3, -0.2), (-0.7, 0.45), (0.9, 0.9)] {
            let (rx, ry) = reference(&d, x, y);
            let (gx, gy) = d.distort(x as f32, y as f32);
            assert!((f64::from(gx) - rx).abs() < 1e-5, "x at ({x}, {y})");
            assert!((f64::from(gy) - ry).abs() < 1e-5, "y at ({x}, {y})");
        }
    }

    #[test]
    fn from_fov_puts_the_principal_point_in_the_centre() {
        let k = Intrinsics::from_fov(200, 100, std::f32::consts::FRAC_PI_2);
        assert!((k.fx - 100.0).abs() < 1e-3);
        assert_eq!((k.fy, k.cx, k.cy), (k.fx, 100.0, 50.0));
    }

    /// A smooth picture, so one grey level of interpolation error is the most a test can see.
    fn smooth(w: u32, h: u32) -> GrayImage {
        GrayImage::from_fn(w, h, |x, y| Luma([(40 + x * 150 / w + y * 60 / h) as u8]))
    }

    #[test]
    fn no_distortion_returns_the_picture() {
        let img = smooth(64, 48);
        let k = Intrinsics::from_fov(64, 48, 1.1);
        let out = undistort(&img, &k, &Distortion::default());
        let worst = img
            .pixels()
            .zip(out.pixels())
            .map(|(a, b)| a.0[0].abs_diff(b.0[0]))
            .max();
        assert!(worst.unwrap() <= 1);
    }

    #[rstest]
    #[case::barrel(Distortion::barrel(0.15))]
    #[case::mixed(Distortion { k1: -0.1, k2: 0.03, p1: 0.004, p2: -0.003, k3: 0.0 })]
    fn matches_a_straightforward_f64_remap(#[case] d: Distortion) {
        let img = smooth(80, 60);
        let k = Intrinsics::from_fov(80, 60, 1.0);
        let out = undistort(&img, &k, &d);
        let sample = |x: f64, y: f64| -> f64 {
            if x < 0.0 || y < 0.0 || x > 79.0 || y > 59.0 {
                return 0.0;
            }
            let (x0, y0) = (x.floor() as u32, y.floor() as u32);
            let (x1, y1) = ((x0 + 1).min(79), (y0 + 1).min(59));
            let (fx, fy) = (x - f64::from(x0), y - f64::from(y0));
            let at = |x, y| f64::from(img.get_pixel(x, y).0[0]);
            let top = at(x0, y0) * (1.0 - fx) + at(x1, y0) * fx;
            let bottom = at(x0, y1) * (1.0 - fx) + at(x1, y1) * fx;
            top * (1.0 - fy) + bottom * fy
        };
        let (fx, fy, cx, cy) = (
            f64::from(k.fx),
            f64::from(k.fy),
            f64::from(k.cx),
            f64::from(k.cy),
        );
        let mut total = 0.0;
        for (x, y, p) in out.enumerate_pixels() {
            let (xd, yd) = reference(&d, (f64::from(x) - cx) / fx, (f64::from(y) - cy) / fy);
            total += (f64::from(p.0[0]) - sample(xd * fx + cx, yd * fy + cy)).abs();
        }
        assert!(total / (80.0 * 60.0) < 0.5, "mean error {}", total / 4800.0);
    }

    #[test]
    fn pixels_taken_from_outside_the_picture_are_transparent_black() {
        let img = RgbaImage::from_pixel(60, 40, Rgba([200, 100, 50, 255]));
        let k = Intrinsics::from_fov(60, 40, 1.0);
        let out = undistort(&img, &k, &Distortion::barrel(0.5));
        assert_eq!(*out.get_pixel(0, 0), Rgba([0, 0, 0, 0]));
        assert_eq!(*out.get_pixel(30, 20), Rgba([200, 100, 50, 255]));
    }

    #[test]
    fn every_channel_count_keeps_the_centre_and_blanks_the_corner() {
        use image::{LumaA, Rgb};
        let k = Intrinsics::from_fov(60, 40, 1.0);
        let d = Distortion::barrel(0.5);
        let grey_alpha = image::ImageBuffer::from_pixel(60, 40, LumaA([90, 255]));
        let rgb = image::ImageBuffer::from_pixel(60, 40, Rgb([9, 8, 7]));
        let (a, b) = (undistort(&grey_alpha, &k, &d), undistort(&rgb, &k, &d));
        assert_eq!(*a.get_pixel(30, 20), LumaA([90, 255]));
        assert_eq!(*a.get_pixel(0, 0), LumaA([0, 0]));
        assert_eq!(*b.get_pixel(30, 20), Rgb([9, 8, 7]));
        assert_eq!(*b.get_pixel(0, 0), Rgb([0, 0, 0]));
    }

    #[test]
    fn an_empty_picture_stays_empty() {
        let out = undistort(
            &GrayImage::new(0, 0),
            &Intrinsics::from_fov(0, 0, 1.0),
            &Distortion::barrel(0.1),
        );
        assert_eq!(out.dimensions(), (0, 0));
    }
}
