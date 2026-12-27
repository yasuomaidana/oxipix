//! Hough transforms: straight lines (standard) and circles (gradient method), following OpenCV.
//!
//! Lines vote with precomputed sine and cosine tables, at one pixel and one degree resolution ([`hough_lines`]) or in
//! chosen steps over a chosen range of angles ([`hough_lines_with`]), and keep the accumulator cells that are local
//! maxima of their four neighbours. [`hough_sharpness`] sums up the same votes per angle. Circles let every edge pixel vote only
//! along its gradient direction, which turns the three-dimensional search into a two-dimensional one; the
//! radius of each centre is then read from the distances to the edge pixels around it. Gradient directions
//! are taken from a Gaussian-smoothed copy (sigma 2).

mod circles;
mod lines;
mod params;

pub use circles::{Circle, CircleParams, hough_circles};
pub use lines::{hough_lines, hough_lines_with, hough_sharpness};
pub use params::{Line, LineError, LineParams};
#[doc(hidden)]
pub use params::{column_term, whole_angles};

#[cfg(test)]
#[path = "hough/tests.rs"]
mod parity;

#[cfg(test)]
mod tests {
    use super::*;
    use image::{GrayImage, Luma};

    fn line_picture() -> GrayImage {
        let mut image = GrayImage::new(80, 60);
        for x in 0..80 {
            image.put_pixel(x, 30, Luma([255]));
        }
        for y in 0..60 {
            image.put_pixel(20, y, Luma([255]));
        }
        image
    }

    #[test]
    fn a_horizontal_and_a_vertical_line_are_found() {
        let lines = hough_lines(&line_picture(), 50);
        let near = |rho: f32, theta: f32| {
            lines
                .iter()
                .any(|(r, t)| (r - rho).abs() <= 1.0 && (t - theta).abs() < 0.02)
        };
        assert!(near(30.0, std::f32::consts::FRAC_PI_2), "{lines:?}");
        assert!(near(20.0, 0.0), "{lines:?}");
        assert!(hough_lines(&line_picture(), 500).is_empty());
        assert!(hough_lines(&GrayImage::new(0, 0), 1).is_empty());
    }

    /// Bright discs with soft edges on a dark background.
    fn discs(circles: &[(f32, f32, f32)]) -> GrayImage {
        GrayImage::from_fn(140, 110, |x, y| {
            let inside = circles
                .iter()
                .any(|(cx, cy, r)| ((x as f32 - cx).hypot(y as f32 - cy)) <= *r);
            Luma([if inside { 220 } else { 20 }])
        })
    }

    #[test]
    fn two_discs_are_found_with_their_radii() {
        let found = hough_circles(
            &discs(&[(40.0, 50.0, 20.0), (100.0, 60.0, 28.0)]),
            &CircleParams {
                min_radius: 15,
                max_radius: 35,
                min_distance: 20.0,
                canny_high: 100.0,
                votes: 60,
            },
        );
        let has = |cx: f32, cy: f32, r: f32| {
            found.iter().any(|c| {
                (c.x - cx).abs() <= 2.0 && (c.y - cy).abs() <= 2.0 && (c.radius - r).abs() <= 2.0
            })
        };
        assert!(has(40.0, 50.0, 20.0), "{found:?}");
        assert!(has(100.0, 60.0, 28.0), "{found:?}");
        assert_eq!(found.len(), 2, "{found:?}");
    }

    #[test]
    fn flat_pictures_have_no_circles_and_bad_radii_panic() {
        let params = CircleParams {
            min_radius: 5,
            max_radius: 9,
            min_distance: 5.0,
            canny_high: 60.0,
            votes: 10,
        };
        assert!(hough_circles(&GrayImage::new(30, 30), &params).is_empty());
        let result = std::panic::catch_unwind(|| {
            hough_circles(
                &GrayImage::new(5, 5),
                &CircleParams {
                    min_radius: 0,
                    ..params
                },
            )
        });
        assert!(result.is_err());
    }
}
