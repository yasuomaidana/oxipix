//! The detectors of a resident picture (Canny, Hough lines and circles) equal their CPU twins.
#![cfg(feature = "imgproc")]

mod canny;
mod circles;
mod hough;
