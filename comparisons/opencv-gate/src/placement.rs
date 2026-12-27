//! Where the content of a stitched picture lies, against the picture its frames were cut from.

use image::RgbaImage;

/// An RGBA picture.
#[derive(Clone)]
pub struct Canvas {
    width: usize,
    height: usize,
    pixels: Vec<u8>,
}

/// Farthest displacement that is looked for, in pixels.
const REACH: isize = 32;
/// Side of the patches that are looked for, and the step between their samples.
const PATCH: usize = 128;
const STEP: usize = 4;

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

    /// Moves the lower half down by a `lines`-th of the height.
    pub fn lower_half_down(&mut self, lines: usize) {
        let row = self.width * 4;
        self.pixels[self.height / 2 * row..].rotate_right(self.height / lines * row);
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

    /// Displacement of the patch of `truth` at `corner` in this picture.
    fn displacement(&self, truth: &Canvas, corner: (usize, usize)) -> (isize, isize) {
        (-REACH..=REACH)
            .flat_map(|dy| (-REACH..=REACH).map(move |dx| (dx, dy)))
            .min_by_key(|&shift| {
                (
                    self.mismatch(truth, corner, shift),
                    shift.0.abs() + shift.1.abs(),
                )
            })
            .expect("at least one shift")
    }

    /// The largest displacement near the corners of the part that only the second frame shows, relative to the first
    /// frame, and the 99.9th percentile of the differences to `truth` over all its samples.
    fn error(&self, truth: &Canvas) -> (isize, usize) {
        let (w, h) = (truth.width, truth.height);
        // The first frame keeps its pixels; a canvas may start left of or above it.
        let origin = self.displacement(truth, (w / 2, h / 5));
        let (left, right) = (w / 10, w * 9 / 10 - PATCH);
        let (top, bottom) = (h * 3 / 5, h * 9 / 10 - PATCH);
        let corner = [(left, top), (right, top), (left, bottom), (right, bottom)]
            .map(|corner| self.displacement(truth, corner))
            .iter()
            .map(|d| (d.0 - origin.0).abs().max((d.1 - origin.1).abs()))
            .max()
            .unwrap_or(0);
        (corner, self.percentile(truth, origin))
    }

    /// The smallest difference that 99.9 % of the samples of `truth` do not exceed; missing pixels differ by 255.
    fn percentile(&self, truth: &Canvas, origin: (isize, isize)) -> usize {
        let mut levels = [0usize; 256];
        for (k, want) in truth.pixels.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = ((k % truth.width) as isize, (k / truth.width) as isize);
            match self.at(x + origin.0, y + origin.1) {
                Some(have) => have
                    .iter()
                    .zip(want)
                    .for_each(|(a, b)| levels[usize::from(a.abs_diff(*b))] += 1),
                None => levels[255] += 4,
            }
        }
        percentile(&levels)
    }
}

/// The 99.9th percentile of a histogram of differences.
pub fn percentile(levels: &[usize; 256]) -> usize {
    let all: usize = levels.iter().sum();
    let mut seen = 0;
    let reached = |n: &usize| {
        seen += n;
        seen * 1000 >= all * 999
    };
    levels.iter().position(reached).unwrap_or(0)
}

/// Both sides against the known picture as JSON: displacement near the corners in pixels (`corner`, `cv_corner`),
/// 99.9th percentile of the differences (`source`, `cv_source`), by how much the one of oxipix is
/// larger (`excess`) and the sizes.
pub fn report(ours: &Canvas, theirs: &Canvas, truth: &Canvas) -> String {
    let (corner, source) = ours.error(truth);
    let (cv_corner, cv_source) = theirs.error(truth);
    let excess = source.saturating_sub(cv_source);
    let size = |c: &Canvas| format!("{}x{}", c.width, c.height);
    format!(
        "{{\"corner\": {corner}, \"source\": {source}, \"cv_corner\": {cv_corner}, \"cv_source\": {cv_source}, \"excess\": {excess}, \
         \"canvas\": \"{}\", \"cv_canvas\": \"{}\", \"true_canvas\": \"{}\"}}",
        size(ours),
        size(theirs),
        size(truth)
    )
}
