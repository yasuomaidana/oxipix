//! What the line transform looks for, what it finds, and why it refuses.

use super::super::orb::math::{FUSED, mul_add};
use std::fmt;

/// The parameters of [`hough_lines_with`](super::hough_lines_with), those of `cv::HoughLines`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineParams {
    /// Step of the distances in pixels: positive and finite as an `f32`.
    pub rho: f64,
    /// Step of the angles in radians: positive and finite as an `f32`.
    pub theta: f64,
    /// Smallest angle in radians: finite as an `f32`, like every angle up to `max_theta`.
    pub min_theta: f64,
    /// Largest angle in radians: finite and at least `min_theta`. It is looked at only if a whole number of steps
    /// leads to it, and not when it is half a turn from `min_theta`, where every line would be found again.
    pub max_theta: f64,
    /// A line needs more votes than this.
    pub threshold: u32,
}

/// A line: the points `(x, y)` with `x * cos(theta) + y * sin(theta) = rho`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Line {
    /// Distance from the origin in pixels, negative on the other side of it.
    pub rho: f32,
    /// Angle of the normal in radians.
    pub theta: f32,
    /// Pixels that lie on it.
    pub votes: u32,
}

/// Why [`hough_lines_with`](super::hough_lines_with) refused to run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum LineError {
    /// `rho` must be positive and finite.
    InvalidRho,
    /// `theta` must be positive and finite.
    InvalidTheta,
    /// `min_theta` and `max_theta` must be in this order, and all angles from one to the other finite as an `f32`.
    InvalidRange,
    /// The steps are so small for this picture that counting the votes needs more than 2^26 cells of four bytes, or
    /// more than 2^22 distances or angles.
    TooFine,
}

impl fmt::Display for LineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidRho => "rho must be positive and finite",
            Self::InvalidTheta => "theta must be positive and finite",
            Self::InvalidRange => {
                "min_theta and max_theta must be finite as an f32 and in this order"
            }
            Self::TooFine => "rho and theta are too small for this picture",
        })
    }
}

impl std::error::Error for LineError {}

/// Cells of the largest accumulator: a page at 600 dpi in tenths of a degree fits.
const MAX_CELLS: f64 = (1 << 26) as f64;
/// Distances of the largest accumulator. An `f32` still tells the halves between them apart.
const MAX_DISTANCES: f64 = (1 << 22) as f64;
/// Angles of the largest accumulator, which need memory of their own when there are few distances.
const MAX_ANGLES: f64 = (1 << 22) as f64;

/// The cells that the votes for a picture go to.
pub(super) struct Grid {
    /// Sine and cosine of every angle, divided by the step of the distances.
    pub(super) angles: Vec<(f32, f32)>,
    /// Distances per angle.
    pub(super) distances: usize,
    rho: f32,
    theta: f32,
    min_theta: f32,
}

impl Grid {
    /// `count` angles from `min_theta` on, for a picture whose sides add up to `sides`.
    fn new(sides: usize, (rho, theta): (f32, f32), min_theta: f32, count: usize) -> Self {
        let inverse = f64::from(1.0 / rho);
        // OpenCV adds up the angles in `f32`, so they drift away from the multiples of the step.
        let angles = std::iter::successors(Some(min_theta), |angle| Some(angle + theta));
        let turned = |angle: f32| {
            let (sin, cos) = f64::from(angle).sin_cos();
            ((sin * inverse) as f32, (cos * inverse) as f32)
        };
        Self {
            angles: angles.take(count).map(turned).collect(),
            distances: distances(sides, rho) as usize,
            rho,
            theta,
            min_theta,
        }
    }

    /// Whole pixels and whole degrees over half a turn.
    pub(super) fn whole(sides: usize) -> Self {
        Self::new(sides, (1.0, 1f64.to_radians() as f32), 0.0, 180)
    }

    /// The cells `params` ask for.
    pub(super) fn of(sides: usize, params: &LineParams) -> Result<Self, LineError> {
        let (rho, theta) = (params.rho as f32, params.theta as f32);
        let (low, high) = (params.min_theta, params.max_theta);
        let step = |v: f32| v.is_finite() && v > 0.0;
        if !step(rho) {
            return Err(LineError::InvalidRho);
        }
        if !step(theta) {
            return Err(LineError::InvalidTheta);
        }
        if !(low.is_finite() && high.is_finite() && low <= high) {
            return Err(LineError::InvalidRange);
        }
        let count = angle_count(high - low, f64::from(theta));
        let distances = f64::from(distances(sides, rho));
        let cells = (count + 2.0) * (distances + 2.0);
        if distances > MAX_DISTANCES || count > MAX_ANGLES || cells > MAX_CELLS {
            return Err(LineError::TooFine);
        }
        Self::new(sides, (rho, theta), low as f32, count as usize).checked()
    }

    /// The grid, unless its angles go beyond an `f32`: such an angle has no sine, nor has any after it.
    fn checked(self) -> Result<Self, LineError> {
        let last = self.angles.len() - 1;
        if self.angles[last].0.is_finite() && self.angle(last).is_finite() {
            Ok(self)
        } else {
            Err(LineError::InvalidRange)
        }
    }

    /// Cells of one angle: its distances and an empty cell on both sides.
    pub(super) fn stride(&self) -> usize {
        self.distances + 2
    }

    /// The cell of distance 0 in the row of an angle.
    pub(super) fn origin(&self) -> usize {
        self.distances.saturating_sub(1) / 2 + 1
    }

    /// The line of cell `at` in the row of the `n`-th angle.
    pub(super) fn line(&self, n: usize, at: usize, votes: u32) -> Line {
        Line {
            rho: (at as isize - self.origin() as isize) as f32 * self.rho,
            theta: self.angle(n),
            votes,
        }
    }

    /// The `n`-th angle, as OpenCV reports it.
    pub(super) fn angle(&self, n: usize) -> f32 {
        mul_add(n as f32, self.theta, self.min_theta)
    }
}

/// Sine and cosine of the angles of [`hough_lines`](super::hough_lines), for the device twin in `oxipix-gpu`.
#[must_use]
pub fn whole_angles() -> Vec<(f32, f32)> {
    Grid::whole(0).angles
}

/// `x * cos` as it enters the sum with `y * sin`: rounded to an `f32` only where the two are not fused.
#[must_use]
pub fn column_term(x: f32, cos: f32) -> f64 {
    let exact = f64::from(x) * f64::from(cos);
    if FUSED { exact } else { f64::from(x * cos) }
}

/// Distances from `-sides` to `sides`, which may be more than any picture has memory for.
fn distances(sides: usize, rho: f32) -> f32 {
    ((2 * sides + 1) as f32 / rho).round_ties_even()
}

/// Angles in `range`, both ends included, without the last one if it is half a turn after the first.
fn angle_count(range: f64, theta: f64) -> f64 {
    let steps = (range / theta).floor();
    let half_turn = (std::f64::consts::PI - steps * theta).abs() < theta / 2.0;
    if steps > 0.0 && half_turn {
        steps
    } else {
        steps + 1.0
    }
}
