//! Where the content of a stitched picture lies, against the picture its frames were cut from.

use image::RgbaImage;

/// An RGBA picture.
#[derive(Clone)]
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

/// Farthest displacement that is looked for, in pixels.
const REACH: isize = 32;
/// Side of the patches that are looked for, and the step between their samples.
const PATCH: usize = 128;
const STEP: usize = 4;
/// Patches that are looked for: a grid over both frames.
const ACROSS: usize = 3;
const DOWN: usize = 6;

impl Canvas {
    pub fn new(picture: RgbaImage) -> Self {
        Self {
            width: picture.width() as usize,
            height: picture.height() as usize,
            pixels: picture.into_raw(),
        }
    }

    /// Reads what [`Canvas::raw`] and `gate_cpp ... dump` write.
    pub fn from_raw(raw: &[u8]) -> Self {
        let side =
            |at: usize| f64::from_le_bytes(raw[at..at + 8].try_into().expect("8 bytes")) as usize;
        Self {
            width: side(0),
            height: side(8),
            pixels: raw[16..].to_vec(),
        }
    }

    pub fn raw(&self) -> Vec<u8> {
        let mut raw = Vec::with_capacity(self.pixels.len() + 16);
        raw.extend((self.width as f64).to_le_bytes());
        raw.extend((self.height as f64).to_le_bytes());
        raw.extend(&self.pixels);
        raw
    }

    /// Width, height and mean.
    pub fn numbers(&self) -> [f64; 3] {
        let sum: u64 = self.pixels.iter().map(|&v| u64::from(v)).sum();
        let mean = sum as f64 / self.pixels.len() as f64;
        [self.width as f64, self.height as f64, mean]
    }

    /// A white picture of this size.
    pub fn blank(&self) -> Self {
        Self {
            pixels: vec![255; self.pixels.len()],
            ..*self
        }
    }

    fn at(&self, x: isize, y: isize) -> Option<&[u8]> {
        let (x, y) = (usize::try_from(x).ok()?, usize::try_from(y).ok()?);
        (x < self.width && y < self.height).then(|| &self.pixels[(y * self.width + x) * 4..][..4])
    }

    /// How different the patch of `truth` at `corner` is from the pixels `shift` away from there.
    fn mismatch(&self, truth: &Canvas, corner: (usize, usize), shift: (isize, isize)) -> u64 {
        let samples =
            (0..PATCH * PATCH / STEP / STEP).map(|k| (k % (PATCH / STEP), k / (PATCH / STEP)));
        samples
            .map(|(i, j)| {
                let (x, y) = (
                    (corner.0 + i * STEP) as isize,
                    (corner.1 + j * STEP) as isize,
                );
                match (self.at(x + shift.0, y + shift.1), truth.at(x, y)) {
                    (Some(a), Some(b)) => u64::from(a[0].abs_diff(b[0])),
                    _ => 255,
                }
            })
            .sum()
    }

    /// Displacement of the patch of `truth` at `corner` in this picture, or `None` where no place stands out: any place
    /// two or more pixels away must fit less than half as well. On a blank canvas all fit alike.
    fn displacement(&self, truth: &Canvas, corner: (usize, usize)) -> Option<(isize, isize)> {
        let shifts = (-REACH..=REACH).flat_map(|dy| (-REACH..=REACH).map(move |dx| (dx, dy)));
        let fits: Vec<_> = shifts
            .map(|shift| (self.mismatch(truth, corner, shift), shift))
            .collect();
        let &(best, at) = fits.iter().min()?;
        let apart = |s: (isize, isize)| (s.0 - at.0).abs().max((s.1 - at.1).abs());
        let rival = fits.iter().filter(|f| apart(f.1) > 1).min()?.0;
        (best * 2 < rival).then_some(at)
    }

    /// The largest displacement of the patches of both frames relative to the middle of the first frame, and that one.
    /// [`REACH`] where a patch is not found.
    fn farthest(&self, truth: &Canvas) -> (isize, (isize, isize)) {
        let (w, h) = (truth.width, truth.height);
        // A canvas may start left of or above the first frame.
        let Some(origin) = self.displacement(truth, (w / 2, h / 5)) else {
            return (REACH, (0, 0));
        };
        let spread = |n: usize, k: usize, of: usize| n / 10 + (n * 4 / 5 - PATCH) * k / (of - 1);
        let moved = |corner| {
            self.displacement(truth, corner).map_or(REACH, |d| {
                (d.0 - origin.0).abs().max((d.1 - origin.1).abs())
            })
        };
        let farthest = (0..ACROSS * DOWN)
            .map(|k| moved((spread(w, k % ACROSS, ACROSS), spread(h, k / ACROSS, DOWN))))
            .max();
        (farthest.unwrap_or(REACH), origin)
    }

    /// By how much `value` is outside of what this picture shows at `(x, y)` and one pixel around it in `channel`.
    fn beyond(&self, (x, y): (isize, isize), channel: usize, value: u8) -> u8 {
        let around = (-1..=1).flat_map(|dy| (-1..=1).map(move |dx| (x + dx, y + dy)));
        let (low, high) = around
            .filter_map(|(x, y)| self.at(x, y))
            .fold((255, 0), |(low, high): (u8, u8), p| {
                (low.min(p[channel]), high.max(p[channel]))
            });
        low.saturating_sub(value).max(value.saturating_sub(high))
    }

    /// How far this picture is from `truth`.
    fn error(&self, truth: &Canvas) -> Misplaced {
        let (corner, origin) = self.farthest(truth);
        let (mut levels, mut far) = ([0usize; 256], 0);
        for (k, want) in truth.pixels.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = ((k % truth.width) as isize, (k / truth.width) as isize);
            let there = (x + origin.0, y + origin.1);
            let Some(have) = self.at(there.0, there.1) else {
                levels[255] += 4;
                far = 255;
                continue;
            };
            for (channel, (&a, &b)) in have.iter().zip(want).enumerate() {
                levels[usize::from(a.abs_diff(b))] += 1;
                if a != b {
                    let shown = truth.beyond((x, y), channel, a);
                    far = far.max(shown).max(self.beyond(there, channel, b));
                }
            }
        }
        let size = (self.width.abs_diff(truth.width)).max(self.height.abs_diff(truth.height));
        Misplaced {
            corner,
            source: percentile(&levels),
            far,
            size,
        }
    }
}

/// How far a stitched picture is from the known one.
struct Misplaced {
    corner: isize,
    source: usize,
    far: u8,
    size: usize,
}

/// The 99.9th percentile of a histogram of differences.
fn percentile(levels: &[usize; 256]) -> usize {
    let all: usize = levels.iter().sum();
    let mut seen = 0;
    let reached = |n: &usize| {
        seen += n;
        seen * 1000 >= all * 999
    };
    levels.iter().position(reached).unwrap_or(0)
}

/// Both sides against the known picture as JSON, each with a `cv_` twin:
/// - `corner`: the largest displacement of a patch in pixels, [`REACH`] for a patch that is not there;
/// - `source`: 99.9th percentile of the differences;
/// - `far`: the largest difference, where a sample may take any value that the other picture shows within a pixel, so
///   that interpolation between pixels is not an error but a wrong row or block is;
/// - `resized`: by how many pixels the canvas is too wide or too high, or too small; and the sizes themselves.
pub fn report(ours: &Canvas, theirs: &Canvas, truth: &Canvas) -> String {
    let side = |c: &Canvas, name: &str| {
        let e = c.error(truth);
        format!(
            "\"{name}corner\": {}, \"{name}source\": {}, \"{name}far\": {}, \"{name}resized\": {}, \"{name}canvas\": \"{}x{}\"",
            e.corner, e.source, e.far, e.size, c.width, c.height
        )
    };
    format!(
        "{{{}, {}, \"true_canvas\": \"{}x{}\"}}",
        side(ours, ""),
        side(theirs, "cv_"),
        truth.width,
        truth.height
    )
}
