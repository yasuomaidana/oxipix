//! The detectors and measures of resident pictures (Canny, Hough lines and circles, template
//! matching, SSIM) agree with their CPU twins.
#![cfg(feature = "imgproc")]

mod canny;
mod circles;
mod hough;
mod ssim;
mod template;
