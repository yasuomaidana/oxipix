//! The Suzuki-Abe raster scans and border following over a zero-framed label image: [`Found`] numbers every border
//! for the hierarchy, [`outermost`] follows only the outermost ones and needs no numbers.

use super::Contour;
use image::GrayImage;

/// Neighbour directions `(dx, dy)`, clockwise on screen (y grows downwards): E, SE, S, SW, W, NW, N, NE.
const DIRS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

/// Pixels of the label image: `0` background, `1` unvisited foreground, `±id` a followed border.
pub(super) trait Label: Copy + Default + Eq {
    /// Unvisited foreground.
    const ONE: Self;
    /// The highest border id the type holds.
    const MAX_ID: usize;
    /// The label `value`, which is within `-MAX_ID..=MAX_ID`.
    fn of(value: i32) -> Self;
    /// The label as an `i32`.
    fn value(self) -> i32;
}

macro_rules! label {
    ($t:ty) => {
        impl Label for $t {
            const ONE: Self = 1;
            const MAX_ID: usize = <$t>::MAX as usize;
            #[inline(always)]
            fn of(value: i32) -> Self {
                value as $t
            }
            #[inline(always)]
            fn value(self) -> i32 {
                i32::from(self)
            }
        }
    };
}
label!(i8);
label!(i16);
label!(i32);

/// Length of the run of `value` at the start of `s`, checked a block of 16 at a time so it vectorises.
#[inline]
fn run_of<L: Label>(s: &[L], value: L) -> usize {
    let mut at = 0;
    for block in s.as_chunks::<16>().0 {
        if block.iter().fold(false, |any, &c| any | (c != value)) {
            break;
        }
        at += 16;
    }
    at + s[at..].iter().take_while(|&&c| c == value).count()
}

/// The label image with its one-pixel zero frame, which is never written: only foreground pixels are.
pub(super) struct Labels<L> {
    f: Vec<L>,
    stride: usize,
}

impl<L: Label> Labels<L> {
    /// Frames `image`, labelling its non-zero pixels [`Label::ONE`].
    pub(super) fn new(image: &GrayImage) -> Self {
        let (w, h) = (image.width() as usize, image.height() as usize);
        let stride = w + 2;
        let mut f = vec![L::default(); stride * (h + 2)];
        if w > 0 {
            for (row, src) in image.as_raw().chunks_exact(w).enumerate() {
                let dst = &mut f[(row + 1) * stride + 1..][..w];
                dst.iter_mut()
                    .zip(src)
                    .for_each(|(d, s)| *d = L::of(i32::from(*s != 0)));
            }
        }
        Self { f, stride }
    }

    /// Elements in a row of the framed image.
    pub(super) fn stride(&self) -> usize {
        self.stride
    }

    /// The same labels in a type that numbers more borders.
    pub(super) fn widen(&self) -> Labels<i32> {
        Labels {
            f: self.f.iter().map(|l| l.value()).collect(),
            stride: self.stride,
        }
    }

    /// Follows the border that starts at pixel `start` (picture position `xy`), marks its pixels with `nbd` and
    /// appends their positions to `path`. `from` is the direction of the background pixel the border was found
    /// next to. The position is stepped along with the index, so no division is needed per border pixel.
    ///
    /// Kept out of line: inlined, it slows down the row scan of pictures with few borders by up to a tenth.
    #[inline(never)]
    fn follow(
        &mut self,
        (start, mut xy): (usize, (i32, i32)),
        from: usize,
        nbd: i32,
        path: &mut Vec<(i32, i32)>,
    ) {
        assert!(self.f[start] != L::default(), "a border starts on ink");
        let stride = self.stride.cast_signed();
        let offsets = DIRS.map(|(dx, dy)| dy as isize * stride + dx as isize);
        // SAFETY: `start` is a non-zero pixel, so it lies inside the frame (the frame is zero and is never
        // written, see `new`), and so does every pixel reached from it: the loops below only move to a
        // neighbour after reading a non-zero label there. All eight neighbours of a pixel inside the frame are
        // inside the buffer, so every `p.offset(offsets[d])` read here is in bounds, and writes only go to
        // non-zero pixels.
        unsafe {
            let start = self.f.as_mut_ptr().add(start);
            let at = |p: *mut L, d: usize| p.offset(*offsets.get_unchecked(d & 7));
            let background = |p: *mut L| *p == L::default();
            let Some(first) = (0..8)
                .map(|k| (from + k) & 7)
                .find(|&d| !background(at(start, d)))
            else {
                *start = L::of(-nbd);
                path.push(xy);
                return;
            };
            let second = at(start, first);
            let (mut cur, mut to_prev) = (start, first);
            loop {
                // Look around `cur` counter-clockwise, beginning after the pixel we came from; that pixel is
                // always foreground, so the search ends.
                let mut d = (to_prev + 7) & 7;
                let mut east_is_background = false;
                let next = loop {
                    let n = at(cur, d);
                    if !background(n) {
                        break n;
                    }
                    east_is_background |= d == 0;
                    d = (d + 7) & 7;
                };
                if east_is_background {
                    *cur = L::of(-nbd);
                } else if *cur == L::ONE {
                    *cur = L::of(nbd);
                }
                path.push(xy);
                if next == start && cur == second {
                    return;
                }
                let step = DIRS[d];
                xy = (xy.0 + step.0, xy.1 + step.1);
                (cur, to_prev) = (next, (d + 4) & 7);
            }
        }
    }
}

/// The borders met so far.
pub(super) struct Found {
    /// `2 * parent + is_hole` per border id. Border 1 is the picture frame, a hole with no parent; border ids from
    /// 2 are the contours in order.
    borders: Vec<u32>,
    pub(super) contours: Vec<Contour>,
    path: Vec<(i32, i32)>,
}

impl Found {
    pub(super) fn new() -> Self {
        Self {
            borders: vec![0, 1],
            contours: Vec::new(),
            path: Vec::new(),
        }
    }

    /// Whether every border a row of `stride - 2` pixels can start still has a number that fits `L`.
    pub(super) fn fits<L: Label>(&self, stride: usize) -> bool {
        self.borders.len() + stride <= L::MAX_ID
    }

    /// Follows the new border starting `at`, records its parent from `lnbd`.
    fn trace<L: Label>(
        &mut self,
        labels: &mut Labels<L>,
        lnbd: usize,
        at: (usize, (i32, i32)),
        is_hole: bool,
    ) {
        let of_lnbd = self.borders[lnbd];
        let (lnbd_hole, lnbd_parent) = (of_lnbd & 1 == 1, (of_lnbd >> 1) as usize);
        let parent = if lnbd_hole == is_hole {
            lnbd_parent
        } else {
            lnbd
        };
        self.borders.push((parent as u32) << 1 | u32::from(is_hole));
        self.path.clear();
        let nbd = self.borders.len() as i32 - 1;
        let from = if is_hole { 0 } else { 4 };
        labels.follow(at, from, nbd, &mut self.path);
        self.contours.push(Contour {
            points: self.path.clone(),
            is_hole,
            parent: (parent > 1).then(|| parent - 2),
        });
    }

    /// Scans row `y` (1-based in the framed image), tracing every border that starts on it.
    pub(super) fn row<L: Label>(&mut self, labels: &mut Labels<L>, y: usize) {
        let stride = labels.stride;
        let (row, w) = (y * stride, stride - 2);
        let mut lnbd = 1usize;
        let mut x = 1;
        while x <= w {
            let i = row + x;
            let v = labels.f[i];
            if v == L::default() {
                // Jump over the run of background to the next foreground pixel of the row.
                x += run_of(&labels.f[i..=row + w], L::default());
                continue;
            }
            if let Some(is_hole) = border_start(&labels.f[i - 1..=i + 1]) {
                if is_hole && v.value() > 1 {
                    lnbd = v.value() as usize;
                }
                self.trace(labels, lnbd, (i, (x as i32 - 1, y as i32 - 1)), is_hole);
            }
            x += 1;
            if labels.f[i] != L::ONE {
                lnbd = labels.f[i].value().unsigned_abs() as usize;
            } else {
                // Inside a run of unvisited foreground only the last pixel can start a border (a hole).
                x += run_of(&labels.f[i + 1..=row + w], L::ONE).saturating_sub(1);
            }
        }
    }
}

/// Whether the foreground pixel in the middle of `around` (left, itself, right) starts an outer border (`false`)
/// or a hole (`true`).
#[inline(always)]
fn border_start<L: Label>(around: &[L]) -> Option<bool> {
    let (left, v, right) = (around[0], around[1], around[2]);
    if v == L::ONE && left == L::default() {
        Some(false)
    } else if v.value() >= 1 && right == L::default() {
        Some(true)
    } else {
        None
    }
}

/// The outermost outer borders of `image`, in raster order.
///
/// Holes and everything inside them are never followed. The pixels of a followed border are labelled `2`, or `-2`
/// where the pixel to the east is outside the shape, so the last label passed on a row tells the inside of a shape
/// (positive) from the outside (negative, or none yet): this is the second algorithm of Suzuki and Abe.
pub(super) fn outermost(image: &GrayImage) -> Vec<Contour> {
    let mut labels = Labels::<i8>::new(image);
    let (stride, w) = (labels.stride, image.width() as usize);
    let (mut contours, mut path) = (Vec::new(), Vec::new());
    for y in 1..image.height() as usize + 1 {
        let row = y * stride;
        let (mut x, mut inside) = (1, false);
        while let Some(skipped) = next_change(&labels.f[row + x..=row + w], inside) {
            x += skipped;
            let i = row + x;
            // Outside, unvisited foreground follows background: a pixel labelled `-2` has background to its east.
            if labels.f[i] == i8::ONE {
                path.clear();
                labels.follow((i, (x as i32 - 1, y as i32 - 1)), 4, 2, &mut path);
                contours.push(Contour {
                    points: path.clone(),
                    is_hole: false,
                    parent: None,
                });
            }
            inside = labels.f[i] > 0;
            x += 1;
        }
    }
    contours
}

/// Position of the first label of `s` that can change the side of the border the scan is on: a negative one when
/// `inside`, else a positive one. The labels are `0`, `1`, `2` and `-2`; eight are tested at a time.
#[inline]
fn next_change(s: &[i8], inside: bool) -> Option<usize> {
    const BIT_1: u64 = 0x0202_0202_0202_0202;
    let (blocks, rest) = s.as_chunks::<8>();
    for (k, block) in blocks.iter().enumerate() {
        let word = u64::from_le_bytes(block.map(i8::cast_unsigned));
        // Bit 1 of every byte: whether the label is negative, and whether it is `1` or has bit 1 set (`2`, `-2`).
        let negative = (word >> 6) & BIT_1;
        let hits = if inside {
            negative
        } else {
            (word | (word << 1)) & BIT_1 & !negative
        };
        if hits != 0 {
            return Some(k * 8 + hits.trailing_zeros() as usize / 8);
        }
    }
    let at = rest
        .iter()
        .position(|&v| if inside { v < 0 } else { v > 0 })?;
    Some(blocks.len() * 8 + at)
}

#[cfg(test)]
mod tests {
    use super::next_change;
    use rstest::rstest;

    /// Every label at every position of a row longer than two blocks, after each label that does not count.
    #[rstest]
    #[case::inside(true, &[0, 1, 2], &[-2])]
    #[case::outside(false, &[0, -2], &[1, 2])]
    fn the_first_label_of_the_other_side_is_found(
        #[case] inside: bool,
        #[case] skipped: &[i8],
        #[case] wanted: &[i8],
    ) {
        for &before in skipped {
            assert_eq!(next_change(&[before; 19], inside), None);
            for (at, &label) in (0..19).flat_map(|at| wanted.iter().map(move |l| (at, l))) {
                let mut row = [before; 19];
                row[at] = label;
                assert_eq!(next_change(&row, inside), Some(at), "{label} at {at}");
            }
        }
    }
}
