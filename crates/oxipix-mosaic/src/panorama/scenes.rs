//! Photos of printed paper with a known camera, for the registration tests.

use super::homography::{Mat3, apply, invert, multiply};
use image::{Rgba, RgbaImage};

/// Printed paper: the grey level at the point `(x, y)`, in dots of the 5x7 type.
pub(super) type Paper<'a> = &'a (dyn Fn(f64, f64) -> f64 + Sync);

/// Grey levels of dark print and of blank paper.
pub(super) const DARK: f64 = 45.0;
pub(super) const BLANK: f64 = 235.0;

/// Dots from one character, and from one row, to the next.
const CELL: (f64, f64) = (6.0, 11.0);
/// Characters in a row of an invoice.
pub(super) const COLUMNS: usize = 42;
/// Dots of blank paper left and right of the rows.
const BORDER: f64 = 12.0;
/// Width of an invoice in dots.
pub(super) const INVOICE_WIDTH: f64 = COLUMNS as f64 * CELL.0 + 2.0 * BORDER;

/// Digits, capitals and a full stop, five columns each with the top dot in the lowest bit.
const TYPE: [[u8; 5]; 37] = [
    [0x3E, 0x51, 0x49, 0x45, 0x3E],
    [0x00, 0x42, 0x7F, 0x40, 0x00],
    [0x42, 0x61, 0x51, 0x49, 0x46],
    [0x21, 0x41, 0x45, 0x4B, 0x31],
    [0x18, 0x14, 0x12, 0x7F, 0x10],
    [0x27, 0x45, 0x45, 0x45, 0x39],
    [0x3C, 0x4A, 0x49, 0x49, 0x30],
    [0x01, 0x71, 0x09, 0x05, 0x03],
    [0x36, 0x49, 0x49, 0x49, 0x36],
    [0x06, 0x49, 0x49, 0x29, 0x1E],
    [0x7E, 0x11, 0x11, 0x11, 0x7E],
    [0x7F, 0x49, 0x49, 0x49, 0x36],
    [0x3E, 0x41, 0x41, 0x41, 0x22],
    [0x7F, 0x41, 0x41, 0x22, 0x1C],
    [0x7F, 0x49, 0x49, 0x49, 0x41],
    [0x7F, 0x09, 0x09, 0x09, 0x01],
    [0x3E, 0x41, 0x49, 0x49, 0x7A],
    [0x7F, 0x08, 0x08, 0x08, 0x7F],
    [0x00, 0x41, 0x7F, 0x41, 0x00],
    [0x20, 0x40, 0x41, 0x3F, 0x01],
    [0x7F, 0x08, 0x14, 0x22, 0x41],
    [0x7F, 0x40, 0x40, 0x40, 0x40],
    [0x7F, 0x02, 0x0C, 0x02, 0x7F],
    [0x7F, 0x04, 0x08, 0x10, 0x7F],
    [0x3E, 0x41, 0x41, 0x41, 0x3E],
    [0x7F, 0x09, 0x09, 0x09, 0x06],
    [0x3E, 0x41, 0x51, 0x21, 0x5E],
    [0x7F, 0x09, 0x19, 0x29, 0x46],
    [0x46, 0x49, 0x49, 0x49, 0x31],
    [0x01, 0x01, 0x7F, 0x01, 0x01],
    [0x3F, 0x40, 0x40, 0x40, 0x3F],
    [0x1F, 0x20, 0x40, 0x20, 0x1F],
    [0x3F, 0x40, 0x38, 0x40, 0x3F],
    [0x63, 0x14, 0x08, 0x14, 0x63],
    [0x07, 0x08, 0x70, 0x08, 0x07],
    [0x61, 0x51, 0x49, 0x45, 0x43],
    [0x00, 0x60, 0x60, 0x00, 0x00],
];

const GOODS: [&str; 16] = [
    "LECHE", "PAN", "QUESO", "ARROZ", "FRIJOL", "TOMATE", "CEBOLLA", "JABON", "ACEITE", "HUEVO",
    "CAFE", "AZUCAR", "SAL", "POLLO", "MANZANA", "AGUA",
];
const KINDS: [&str; 8] = [
    "ENTERA", "BLANCO", "FRESCO", "GRANDE", "1 KG", "500 G", "2 L", "ORGANICO",
];

/// A repeatable number for a place.
pub(super) fn hash(a: u32, b: u32) -> u32 {
    let mixed = (a.wrapping_mul(374_761_393) ^ b.wrapping_mul(668_265_263))
        .wrapping_add(b)
        .wrapping_mul(1_274_126_177);
    let mixed = (mixed ^ (mixed >> 15)).wrapping_mul(2_246_822_519);
    mixed ^ (mixed >> 13)
}

/// Rows `goods, kind, quantity, price` of a long grocery invoice; `seed` picks the goods.
pub(super) fn invoice(rows: u32, seed: u32) -> Vec<String> {
    (0..rows)
        .map(|row| {
            let pick = |of: u32, n: usize| hash(row + seed * 1000, of) as usize % n;
            let name = format!("{} {}", GOODS[pick(1, 16)], KINDS[pick(2, 8)]);
            let price = format!("{}.{:02}", 5 + pick(3, 190), pick(4, 20) * 5);
            format!("{name:<26}{:>3}{price:>13}", 1 + pick(5, 4))
        })
        .collect()
}

/// Whether `(x, y)` is on a printed dot of `rows`.
pub(super) fn printed(rows: &[String], x: f64, y: f64) -> bool {
    let (column, line) = ((x - BORDER) / CELL.0, y / CELL.1);
    if column < 0.0 || line < 0.0 {
        return false;
    }
    let Some(letter) = rows
        .get(line as usize)
        .and_then(|r| r.as_bytes().get(column as usize))
    else {
        return false;
    };
    let glyph = match letter {
        b'0'..=b'9' => letter - b'0',
        b'A'..=b'Z' => letter - b'A' + 10,
        b'.' => 36,
        _ => return false,
    };
    let (dot_x, dot_y) = (column.fract() * CELL.0, line.fract() * CELL.1);
    dot_x < 5.0 && dot_y < 7.0 && TYPE[glyph as usize][dot_x as usize] >> dot_y as u32 & 1 == 1
}

/// One photo: where the camera is and how the light falls.
#[derive(Clone, Copy)]
pub(super) struct Shot {
    /// Size of the photo in pixels.
    pub size: (u32, u32),
    /// Dots of the paper across the photo.
    pub span: f64,
    /// Paper position, in dots, at the middle of the photo.
    pub centre: (f64, f64),
    /// Turn of the camera in degrees.
    pub tilt: f64,
    /// Change of the distance to the paper from the middle to the right and to the lower edge.
    pub lean: (f64, f64),
    /// Share of the light lost from the brightest to the darkest corner.
    pub shade: f64,
    /// Largest deviation of the sensor noise, in grey levels.
    pub noise: i32,
    pub seed: u32,
}

impl Shot {
    /// The homography from the photo's pixels to the paper.
    pub(super) fn to_paper(self) -> Mat3 {
        let (w, h) = (f64::from(self.size.0), f64::from(self.size.1));
        let scale = self.span / w;
        let (sin, cos) = self.tilt.to_radians().sin_cos();
        let (gx, gy) = (self.lean.0 * 2.0 / w, self.lean.1 * 2.0 / h);
        let centred = [
            1.0,
            0.0,
            0.5 - w / 2.0,
            0.0,
            1.0,
            0.5 - h / 2.0,
            0.0,
            0.0,
            1.0,
        ];
        let lens = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, gx, gy, 1.0];
        let place = [
            scale * cos,
            -scale * sin,
            self.centre.0,
            scale * sin,
            scale * cos,
            self.centre.1,
            0.0,
            0.0,
            1.0,
        ];
        multiply(&place, &multiply(&lens, &centred))
    }

    /// The photo of `paper`, `width` dots wide, on a dark desk.
    pub(super) fn take(self, paper: Paper, width: f64) -> RgbaImage {
        let map = self.to_paper();
        let (w, h) = (f64::from(self.size.0), f64::from(self.size.1));
        let turned = hash(self.seed, 77) % 4;
        let mut out = RgbaImage::new(self.size.0, self.size.1);
        for (x, y, pixel) in out.enumerate_pixels_mut() {
            let mut sum = 0.0;
            for (dx, dy) in [(-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)] {
                let (u, v) = apply(&map, (f64::from(x) + dx, f64::from(y) + dy));
                sum += if !(0.0..width).contains(&u) {
                    30.0
                } else {
                    paper(u, v)
                };
            }
            // The bright corner moves from photo to photo.
            let across = (f64::from(x) / w - f64::from(turned & 1)).abs();
            let down = (f64::from(y) / h - f64::from(turned >> 1)).abs();
            let light = 1.0 - self.shade * (across + down) / 2.0;
            let grain = hash(x + y * self.size.0, self.seed) as i32 % (self.noise + 1);
            let v = (sum / 4.0 * light) as i32 + grain;
            let v = v.clamp(0, 255) as u8;
            *pixel = Rgba([v, v, v - v / 12, 255]);
        }
        out
    }
}

/// The largest distance, over the corners of a photo, between where `found` and `truth` put them.
pub(super) fn corner_error(found: &Mat3, truth: &Mat3, (w, h): (u32, u32)) -> f64 {
    let (right, bottom) = (f64::from(w - 1), f64::from(h - 1));
    [(0.0, 0.0), (right, 0.0), (right, bottom), (0.0, bottom)]
        .into_iter()
        .map(|corner| {
            let (a, b) = (apply(found, corner), apply(truth, corner));
            (a.0 - b.0).hypot(a.1 - b.1)
        })
        .fold(0.0, f64::max)
}

/// The true maps from each photo to the first one.
pub(super) fn truth(shots: &[Shot]) -> Vec<Mat3> {
    let first = invert(&shots[0].to_paper()).expect("a camera map");
    shots
        .iter()
        .map(|s| multiply(&first, &s.to_paper()))
        .collect()
}

/// Photos of an invoice taken by hand from top to bottom. Each shares `overlap` of its height with the one before,
/// and neighbours are turned to opposite sides by up to `tilt` degrees.
pub(super) fn handheld(size: (u32, u32), count: u32, overlap: f64, tilt: f64) -> Vec<Shot> {
    let mut y = 0.0;
    (0..count)
        .map(|i| {
            let shake = |of: u32| f64::from(hash(i, of) % 2001) / 1000.0 - 1.0;
            let span = INVOICE_WIDTH * 1.06 * (1.0 + 0.05 * shake(1));
            let height = span * f64::from(size.1) / f64::from(size.0);
            y += if i == 0 {
                height / 2.0 + 5.0
            } else {
                height * (1.0 - overlap)
            };
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            Shot {
                size,
                span,
                centre: (INVOICE_WIDTH / 2.0 + 6.0 * shake(2), y),
                tilt: side * tilt * (0.7 + 0.3 * shake(3).abs()),
                lean: (0.03 * shake(4), 0.03 * shake(5)),
                shade: 0.4,
                noise: 12,
                seed: i + 1,
            }
        })
        .collect()
}

/// Photos of these rows.
pub(super) fn photos(shots: &[Shot], rows: &[String]) -> Vec<RgbaImage> {
    photos_in(shots, rows, &|_| DARK)
}

/// Photos of these rows, each printed in the grey level that `ink` gives for its number.
pub(super) fn photos_in(
    shots: &[Shot],
    rows: &[String],
    ink: &(dyn Fn(usize) -> f64 + Sync),
) -> Vec<RgbaImage> {
    let longest = rows.iter().map(String::len).max().unwrap_or(0);
    let width = longest.max(COLUMNS) as f64 * CELL.0 + 2.0 * BORDER;
    let paper = |x: f64, y: f64| match printed(rows, x, y) {
        true => ink((y / CELL.1) as usize),
        false => BLANK,
    };
    shots.iter().map(|s| s.take(&paper, width)).collect()
}

/// A page of 64 lines of 110 small characters whose paper darkens towards the lower right corner, with grain and a
/// few specks.
pub(super) fn page(w: u32, h: u32) -> RgbaImage {
    let ink = |x: u32, y: u32| {
        let glyph = hash(x * 110 / w, y * 64 / h);
        let (dot_x, dot_y) = (x * 770 / w % 7, y * 704 / h % 11);
        let margin = !(w / 12..w - w / 12).contains(&x) || !(h / 12..h - h / 12).contains(&y);
        !margin && dot_x < 5 && dot_y < 7 && glyph >> ((dot_x + dot_y * 5) % 27) & 1 == 1
    };
    RgbaImage::from_fn(w, h, |x, y| {
        let grain = hash(x, y);
        let base = if ink(x, y) { 40 } else { 235 };
        let shade = (x * 60 / w + y * 60 / h) / 2;
        let speck = if grain.is_multiple_of(4000) { 150 } else { 0 };
        let v = (base - base * shade / 255 + (grain >> 16) % 16).saturating_sub(speck) as u8;
        Rgba([v, v, v - v / 12, 255])
    })
}

/// The first and the last row, in fractions, that the middle of a photo shows.
fn rows_seen(shot: &Shot) -> (f64, f64) {
    let half = shot.span * f64::from(shot.size.1) / f64::from(shot.size.0) / 2.0;
    (
        (shot.centre.1 - half) / CELL.1,
        (shot.centre.1 + half) / CELL.1,
    )
}

/// The row with another price.
fn repriced(row: &str, seed: u32) -> String {
    format!("{}{:>10}.50", &row[..29], 10 + hash(seed, 9) % 190)
}

/// Rows of one long invoice that two photos of it, 660x880 pixels each, could be put together at wrongly.
#[derive(Clone, Copy, Debug)]
pub(super) enum Run {
    /// No overlap: the last rows of the first photo are bought again at the top of the second one.
    BoughtAgain { rows: usize, same_price: bool },
    /// The same with nothing but blank paper around the run; with `other_digit`, one digit of it is not the same.
    Alone { rows: usize, other_digit: bool },
    /// A true overlap of a twentieth and a run of rows that is bought again below it.
    BelowOverlap { rows: usize },
    /// A true overlap of a quarter with a single row in it.
    OneRowShared,
}

/// Copies `n` rows from `from` to `to`, each as `change` makes it of its number and text.
fn copy(
    rows: &mut [String],
    (from, to, n): (usize, usize, usize),
    change: &dyn Fn(usize, &str) -> String,
) {
    for i in 0..n {
        rows[to + i] = change(i, &rows[from + i]);
    }
}

/// Where the two photos of such an invoice are taken.
fn shots_of(run: Run) -> Vec<Shot> {
    let (overlap, tilt) = match run {
        Run::BoughtAgain { .. } => (-0.1, 4.0),
        Run::Alone { .. } => (-0.1, 1.0),
        Run::BelowOverlap { .. } => (0.05, 4.0),
        Run::OneRowShared => (0.25, 4.0),
    };
    handheld((660, 880), 2, overlap, tilt)
}

/// The two photos of such an invoice.
pub(super) fn long_invoice(run: Run) -> Vec<RgbaImage> {
    let shots = shots_of(run);
    let (end, start) = (
        rows_seen(&shots[0]).1 as usize,
        rows_seen(&shots[1]).0.ceil() as usize,
    );
    let mut rows = invoice(100, 3);
    let same = |_: usize, row: &str| row.to_string();
    let new_price = |i: usize, row: &str| repriced(row, i as u32);
    let one_digit = |i: usize, row: &str| match i {
        2 => format!("{}7{}", &row[..38], &row[39..]),
        _ => row.to_string(),
    };
    match run {
        Run::BoughtAgain {
            rows: n,
            same_price,
        } => {
            let change: &dyn Fn(usize, &str) -> String =
                if same_price { &same } else { &new_price };
            copy(&mut rows, (end - 1 - n, start + 1, n), change);
        }
        Run::Alone {
            rows: n,
            other_digit,
        } => {
            let change: &dyn Fn(usize, &str) -> String =
                if other_digit { &one_digit } else { &same };
            copy(&mut rows, (end - n, start, n), change);
            rows[end..start].fill(String::new());
            rows[end - n - 1].clear();
            rows[start + n].clear();
        }
        Run::BelowOverlap { rows: n } => copy(&mut rows, (end - 1 - n, end + 4, n), &same),
        Run::OneRowShared => {
            let only = rows[start + 3].clone();
            rows[start - 2..end + 2].fill(String::new());
            rows[start + 3] = only;
        }
    }
    photos(&shots, &rows)
}

/// Rows of a heading.
const HEADING: usize = 8;

/// Two pages that are alike in part.
#[derive(Clone, Copy, Debug)]
pub(super) enum Pages {
    /// The first page ends in a few rows and blank paper, and the second one starts with those rows.
    RowsThenBlank { rows: usize },
    /// One form filled in twice, with this many digits in each field.
    Form { digits: usize },
    /// A form of which only the first rows are filled in, then a full one.
    FormHalfEmpty,
    /// The same dark heading on two pages, and other rows below it in this grey level.
    FaintBelowHeading { ink: f64 },
}

/// A photo of each of the two pages, 660x880 pixels each.
pub(super) fn two_pages(kind: Pages, reversed: bool) -> Vec<RgbaImage> {
    let rows = invoice(100, 3);
    let mut pages = match kind {
        Pages::RowsThenBlank { rows: n } => {
            let shared = invoice(n as u32, 8);
            [
                [&rows[..20], &shared].concat(),
                [&[String::new()], &shared[..], &rows[50..90]].concat(),
            ]
        }
        Pages::Form { digits } => [1, 2].map(|copy| {
            let field = |i: usize| hash(i as u32, copy) % 10u32.pow(digits as u32);
            let row = |(i, row): (usize, &String)| format!("{}{:>16}", &row[..26], field(i));
            rows.iter().enumerate().map(row).collect()
        }),
        Pages::FormHalfEmpty => [rows[..8].to_vec(), rows],
        Pages::FaintBelowHeading { .. } => {
            [4, 5].map(|seed| [&rows[..HEADING], &invoice(80, seed)].concat())
        }
    };
    let ink = |row: usize| match kind {
        Pages::FaintBelowHeading { ink } if row >= HEADING => ink,
        _ => DARK,
    };
    if reversed {
        pages.reverse();
    }
    let mut shots = handheld((660, 880), 2, 0.0, 4.0);
    shots[1].centre = shots[0].centre;
    if matches!(kind, Pages::FaintBelowHeading { .. }) {
        shots.iter_mut().for_each(|shot| shot.noise = 4);
    }
    shots
        .chunks(1)
        .zip(&pages)
        .flat_map(|(shot, page)| photos_in(shot, page, &ink))
        .collect()
}

/// Two photos, 1500x2000 pixels each, of pages of 126 small characters a row. The second page is the first one
/// bought again, with another amount in a single place.
pub(super) fn small_print_bought_again() -> Vec<RgbaImage> {
    let thirds = [3, 4, 5].map(|seed| invoice(110, seed));
    let first: Vec<String> = (0..110)
        .map(|row| thirds.each_ref().map(|third| third[row].as_str()).concat())
        .collect();
    let mut second = first.clone();
    second[60] = [&thirds[0][60], &repriced(&thirds[1][60], 1), &thirds[2][60]]
        .map(String::as_str)
        .concat();
    let mut shots = handheld((1500, 2000), 2, 0.0, 3.0);
    for shot in &mut shots {
        // Three invoices side by side fill the photo.
        shot.span *= 2.85;
        shot.centre = (1.5 * INVOICE_WIDTH - 2.0 * BORDER, 1.9 * INVOICE_WIDTH);
    }
    let mut frames = photos(&shots[..1], &first);
    frames.extend(photos(&shots[1..], &second));
    frames
}
