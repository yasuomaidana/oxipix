use std::error::Error;
use std::io::Cursor;

use image::codecs::jpeg::{JpegEncoder, PixelDensity, PixelDensityUnit};
use image::{DynamicImage, GrayImage, ImageBuffer, ImageFormat, LumaA, Rgb, RgbImage, RgbaImage};
use rstest::{fixture, rstest};

use super::DensityUnit::{Centimetre, Inch, Metre, Unknown};
use super::*;

/// The largest value of a four-byte integer of a PNG file.
const PNG_MAX: u32 = i32::MAX as u32;

#[fixture]
fn density(
    #[default(300)] x: u32,
    #[default(72)] y: u32,
    #[default(Inch)] unit: DensityUnit,
) -> Density {
    Density::new(x, y, unit).unwrap()
}

/// 7 x 5 pixels, all different.
fn picture() -> RgbImage {
    RgbImage::from_fn(7, 5, |x, y| {
        Rgb([x as u8 * 30, y as u8 * 50, (x * y) as u8 * 9])
    })
}

fn encoded(format: ImageFormat) -> Vec<u8> {
    let mut file = Cursor::new(Vec::new());
    picture().write_to(&mut file, format).unwrap();
    file.into_inner()
}

/// The outcome of a read in a form that can be compared: the errors hold an `ImageError`, which cannot.
fn outcome(file: &[u8]) -> String {
    match read_density(file) {
        Ok(None) => "none".into(),
        Ok(Some(found)) => format!("{} {} {:?}", found.x(), found.y(), found.unit()),
        Err(error) => format!("{error:?}"),
    }
}

/// A PNG chunk with a correct checksum.
fn chunk(kind: &[u8; 4], data: &[u8]) -> Vec<u8> {
    let mut bytes = (data.len() as u32).to_be_bytes().to_vec();
    bytes.extend_from_slice(kind);
    bytes.extend_from_slice(data);
    bytes.extend_from_slice(&super::png::crc32(&bytes[4..]).to_be_bytes());
    bytes
}

fn phys(x: u32, y: u32, unit: u8) -> Vec<u8> {
    let data = [&x.to_be_bytes()[..], &y.to_be_bytes()[..], &[unit]].concat();
    chunk(b"pHYs", &data)
}

/// A PNG made of the signature, `IHDR` and `chunks`. The pixel data is never looked at.
fn png_file(chunks: &[Vec<u8>]) -> Vec<u8> {
    let header = chunk(b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 0, 0, 0, 0]);
    [b"\x89PNG\r\n\x1a\n".to_vec(), header, chunks.concat()].concat()
}

fn idat() -> Vec<u8> {
    chunk(b"IDAT", &[1, 2, 3])
}

fn iend() -> Vec<u8> {
    chunk(b"IEND", &[])
}

fn segment(marker: u8, body: &[u8]) -> Vec<u8> {
    let length = (body.len() as u16 + 2).to_be_bytes();
    [&[0xFF, marker], &length[..], body].concat()
}

fn jfif(unit: u8, x: u16, y: u16) -> Vec<u8> {
    let body = [
        b"JFIF\0\x01\x02",
        &[unit][..],
        &x.to_be_bytes(),
        &y.to_be_bytes(),
        &[0, 0],
    ]
    .concat();
    segment(0xE0, &body)
}

/// A JPEG made of the start marker, `segments` and the start of a scan.
fn jpeg_file(segments: &[Vec<u8>]) -> Vec<u8> {
    [vec![0xFF, 0xD8], segments.concat(), segment(0xDA, &[0; 6])].concat()
}

#[rstest]
#[case(72, 2_835)]
#[case(96, 3_780)]
#[case(150, 5_906)]
#[case(300, 11_811)]
#[case(600, 23_622)]
#[case(1_200, 47_244)]
fn png_stores_whole_pixels_per_metre(#[case] per_inch: u32, #[case] stored: u32) {
    let file = encode_with_density(
        &picture(),
        ImageFormat::Png,
        density(per_inch, per_inch, Inch),
    )
    .unwrap();
    let read = read_density(&file).unwrap().unwrap();
    assert_eq!(read, density(stored, stored, Metre));
    let (x, y) = read.pixels_per_inch().unwrap();
    assert_eq!(
        (x.round(), y.round()),
        (u64::from(per_inch), u64::from(per_inch))
    );
}

#[test]
fn three_hundred_per_inch_reads_back_as_an_exact_fraction() {
    let (x, _) = density(11_811, 11_811, Metre).pixels_per_inch().unwrap();
    // 11,811 * 0.0254 = 299.9994 = 1,499,997 / 5,000.
    assert_eq!((x.numerator(), x.denominator()), (1_499_997, 5_000));
    assert_eq!(x.to_f64(), 299.9994);
    assert_eq!(x.round(), 300);
}

#[test]
fn every_whole_value_per_inch_survives_a_png() {
    for per_inch in 1..=10_000 {
        let stored = density(per_inch, 1, Inch)
            .stored_in(ImageFormat::Png)
            .unwrap();
        assert_eq!(
            stored.pixels_per_inch().unwrap().0.round(),
            u64::from(per_inch)
        );
    }
}

#[rstest]
#[case(Inch, Some((300, 1)), Some((1_500_000, 127)))]
#[case(Centimetre, Some((762, 1)), Some((30_000, 1)))]
#[case(Metre, Some((381, 50)), Some((300, 1)))]
#[case(Unknown, None, None)]
fn conversions_are_exact(
    #[case] unit: DensityUnit,
    #[case] per_inch: Option<(u64, u64)>,
    #[case] per_metre: Option<(u64, u64)>,
) {
    let parts = |pair: Option<(Ratio, Ratio)>| pair.map(|(x, _)| (x.numerator(), x.denominator()));
    let found = density(300, 1, unit);
    assert_eq!(parts(found.pixels_per_inch()), per_inch);
    assert_eq!(parts(found.pixels_per_metre()), per_metre);
}

#[rstest]
#[case(1, 2, 1)]
#[case(3, 2, 2)]
#[case(4, 3, 1)]
#[case(5, 3, 2)]
#[case(u64::from(u32::MAX) * 5_000, 127, 169_093_200_591)]
fn ratios_round_halves_up(#[case] numerator: u64, #[case] denominator: u64, #[case] rounded: u64) {
    assert_eq!(Ratio::new(numerator, denominator).round(), rounded);
}

#[rstest]
#[case(
    ImageFormat::Png,
    density(300, 72, Inch),
    density(11_811, 2_835, Metre)
)]
#[case(
    ImageFormat::Png,
    density(118, 40, Centimetre),
    density(11_800, 4_000, Metre)
)]
#[case(
    ImageFormat::Png,
    density(PNG_MAX, 1, Metre),
    density(PNG_MAX, 1, Metre)
)]
#[case(ImageFormat::Png, density(4, 3, Unknown), density(4, 3, Unknown))]
#[case(
    ImageFormat::Jpeg,
    density(300, 65_535, Inch),
    density(300, 65_535, Inch)
)]
#[case(
    ImageFormat::Jpeg,
    density(118, 40, Centimetre),
    density(118, 40, Centimetre)
)]
#[case(
    ImageFormat::Jpeg,
    density(11_811, 2_835, Metre),
    density(300, 72, Inch)
)]
#[case(ImageFormat::Jpeg, density(4, 3, Unknown), density(4, 3, Unknown))]
fn a_written_density_reads_back_as_stored(
    #[case] format: ImageFormat,
    #[case] written: Density,
    #[case] stored: Density,
) {
    let file = encode_with_density(&picture(), format, written).unwrap();
    assert_eq!(read_density(&file).unwrap(), Some(stored));
    assert_eq!(written.stored_in(format).unwrap(), stored);
}

#[rstest]
#[case(ImageFormat::Png, density(PNG_MAX + 1, 1, Metre), "OutOfRange")]
#[case(ImageFormat::Png, density(1, 54_546_094, Inch), "OutOfRange")]
#[case(ImageFormat::Png, density(1, u32::MAX, Centimetre), "OutOfRange")]
#[case(ImageFormat::Jpeg, density(65_536, 1, Inch), "OutOfRange")]
#[case(ImageFormat::Jpeg, density(300, 19, Metre), "OutOfRange")]
#[case(ImageFormat::Gif, density(1, 1, Inch), "UnsupportedFormat")]
fn a_density_the_format_cannot_hold_is_refused(
    #[case] format: ImageFormat,
    #[case] written: Density,
    #[case] error: &str,
) {
    let refused = encode_with_density(&picture(), format, written).unwrap_err();
    assert_eq!(format!("{refused:?}"), error);
}

#[rstest]
#[case(0, 1)]
#[case(1, 0)]
fn a_density_of_zero_cannot_be_made(#[case] x: u32, #[case] y: u32) {
    assert!(matches!(Density::new(x, y, Inch), Err(DensityError::Zero)));
}

#[rstest]
#[case::no_field(png_file(&[idat(), iend()]), "none")]
#[case::metres(png_file(&[phys(11_811, 2_835, 1), idat()]), "11811 2835 Metre")]
#[case::aspect_ratio(png_file(&[phys(4, 3, 0), idat()]), "4 3 Unknown")]
#[case::above_the_png_limit(png_file(&[phys(u32::MAX, 1, 1), idat()]), "4294967295 1 Metre")]
#[case::after_other_chunks(png_file(&[chunk(b"gAMA", &[0; 4]), phys(1, 2, 1), idat()]), "1 2 Metre")]
#[case::after_the_pixels(png_file(&[idat(), phys(1, 2, 1), iend()]), "none")]
#[case::empty_field(png_file(&[chunk(b"pHYs", &[]), idat()]), "WrongLength { found: 0 }")]
#[case::short_field(png_file(&[chunk(b"pHYs", &[1; 8]), idat()]), "WrongLength { found: 8 }")]
#[case::long_field(png_file(&[chunk(b"pHYs", &[1; 10]), idat()]), "WrongLength { found: 10 }")]
#[case::huge_field(png_file(&[b"\x7F\xFF\xFF\xFFpHYs".to_vec()]), "WrongLength { found: 2147483647 }")]
#[case::huge_other_chunk(png_file(&[b"\x7F\xFF\xFF\xFFtEXt".to_vec()]), "Truncated")]
#[case::impossible_length(png_file(&[b"\x80\0\0\0tEXt".to_vec()]), "Malformed(\"chunk length\")")]
#[case::unit(png_file(&[phys(1, 1, 2), idat()]), "BadUnit(2)")]
#[case::zero_x(png_file(&[phys(0, 1, 1), idat()]), "Zero")]
#[case::zero_y(png_file(&[phys(1, 0, 0), idat()]), "Zero")]
#[case::twice(png_file(&[phys(1, 1, 1), phys(1, 1, 1), idat()]), "Duplicate")]
#[case::no_pixels(png_file(&[phys(1, 1, 1), iend()]), "Malformed(\"no image data\")")]
#[case::chunk_name(png_file(&[chunk(b"p\0Ys", &[])]), "Malformed(\"chunk name\")")]
#[case::second_header(png_file(&[chunk(b"IHDR", &[0; 13]), idat()]), "Malformed(\"IHDR\")")]
#[case::short_header([&png_file(&[])[..8], &chunk(b"IHDR", &[0; 12])].concat(), "Malformed(\"IHDR\")")]
#[case::no_header([&png_file(&[])[..8], &idat()].concat(), "Malformed(\"IHDR\")")]
fn png_headers(#[case] file: Vec<u8>, #[case] expected: &str) {
    assert_eq!(outcome(&file), expected);
}

#[test]
fn a_png_field_with_a_wrong_checksum_is_an_error() {
    let mut field = phys(1, 1, 1);
    field[9] ^= 1;
    assert_eq!(outcome(&png_file(&[field, idat()])), "BadCrc");
}

#[rstest]
#[case::no_field(jpeg_file(&[]), "none")]
#[case::inch(jpeg_file(&[jfif(1, 300, 72)]), "300 72 Inch")]
#[case::centimetre(jpeg_file(&[jfif(2, 118, 40)]), "118 40 Centimetre")]
#[case::aspect_ratio(jpeg_file(&[jfif(0, 4, 3)]), "4 3 Unknown")]
#[case::after_exif(jpeg_file(&[segment(0xE1, b"Exif\0\0"), jfif(1, 9, 8)]), "9 8 Inch")]
#[case::exif_only(jpeg_file(&[segment(0xE1, b"Exif\0\0")]), "none")]
#[case::extension_only(jpeg_file(&[segment(0xE0, b"JFXX\0\x10")]), "none")]
#[case::same_name_elsewhere(jpeg_file(&[segment(0xE1, b"JFIF\0")]), "none")]
#[case::fill_bytes(jpeg_file(&[vec![0xFF, 0xFF], jfif(1, 9, 8)]), "9 8 Inch")]
#[case::short_field(jpeg_file(&[segment(0xE0, b"JFIF\0\x01\x02\x01\0\x01\0\x01\0")]), "WrongLength { found: 13 }")]
#[case::empty_field(jpeg_file(&[segment(0xE0, b"JFIF\0")]), "WrongLength { found: 5 }")]
#[case::unit(jpeg_file(&[jfif(3, 1, 1)]), "BadUnit(3)")]
#[case::zero_x(jpeg_file(&[jfif(1, 0, 1)]), "Zero")]
#[case::zero_y(jpeg_file(&[jfif(0, 1, 0)]), "Zero")]
#[case::twice(jpeg_file(&[jfif(1, 1, 1), jfif(1, 1, 1)]), "Duplicate")]
#[case::segment_length(jpeg_file(&[vec![0xFF, 0xE1, 0, 1]]), "Malformed(\"segment length\")")]
#[case::no_marker(jpeg_file(&[vec![0x12, 0x34]]), "Malformed(\"marker\")")]
#[case::end_without_scan(vec![0xFF, 0xD8, 0xFF, 0xD9], "Malformed(\"marker\")")]
fn jpeg_headers(#[case] file: Vec<u8>, #[case] expected: &str) {
    assert_eq!(outcome(&file), expected);
}

#[rstest]
#[case::empty(b"")]
#[case::gif(b"GIF89a\x01\0\x01\0")]
#[case::tiff(b"II*\0\x08\0\0\0")]
#[case::text(b"not a picture")]
fn other_formats_have_no_density(#[case] file: &[u8]) {
    assert_eq!(outcome(file), "none");
    let refused = set_density(file, density(300, 300, Inch));
    assert!(matches!(refused, Err(DensityError::UnsupportedFormat)));
}

/// Every prefix that ends before the mark of the pixel data is an error, whether or not the field was already seen.
/// `rest` is what follows that mark.
#[rstest]
#[case::png(png_file(&[phys(1, 2, 1), chunk(b"tIME", &[0; 7]), idat()]), 8, 7)]
#[case::jpeg(jpeg_file(&[segment(0xE1, b"Exif\0\0"), jfif(1, 9, 8), segment(0xDB, &[0; 9])]), 2, 8)]
fn a_truncated_header_is_an_error(
    #[case] file: Vec<u8>,
    #[case] signature: usize,
    #[case] rest: usize,
) {
    let header = file.len() - rest;
    for end in signature..header {
        assert_eq!(outcome(&file[..end]), "Truncated", "{end} bytes");
    }
    for end in header..file.len() {
        assert_eq!(outcome(&file[..end]), outcome(&file), "{end} bytes");
    }
}

/// No byte flipped anywhere makes a read or a write panic.
#[rstest]
#[case::png(encoded(ImageFormat::Png))]
#[case::jpeg(encoded(ImageFormat::Jpeg))]
fn damaged_files_do_not_panic(#[case] file: Vec<u8>) {
    for at in 0..file.len() {
        for flip in [0x01, 0x80, 0xFF] {
            let mut damaged = file.clone();
            damaged[at] ^= flip;
            let _ = read_density(&damaged);
            let _ = set_density(&damaged, density(300, 300, Inch));
        }
        let _ = set_density(&file[..at], density(300, 300, Inch));
    }
}

#[test]
fn a_png_of_the_codec_has_no_density() {
    assert_eq!(outcome(&encoded(ImageFormat::Png)), "none");
}

/// The codec always writes the header, with an aspect ratio of 1 to 1.
#[test]
fn a_jpeg_of_the_codec_has_an_aspect_ratio() {
    assert_eq!(outcome(&encoded(ImageFormat::Jpeg)), "1 1 Unknown");
}

#[rstest]
#[case(ImageFormat::Png)]
#[case(ImageFormat::Jpeg)]
fn the_pixels_do_not_change(#[case] format: ImageFormat) {
    let plain = image::load_from_memory(&encoded(format)).unwrap();
    let file = encode_with_density(&picture(), format, density(300, 72, Inch)).unwrap();
    assert_eq!(image::load_from_memory(&file).unwrap(), plain);
}

#[rstest]
fn a_png_holds_the_pixels_passed_in(density: Density) {
    let grey = GrayImage::from_fn(3, 2, |x, y| image::Luma([(x * 80 + y) as u8]));
    let rgba = RgbaImage::from_fn(3, 2, |x, y| {
        image::Rgba([x as u8, y as u8, 7, x as u8 * 100])
    });
    let deep = ImageBuffer::<LumaA<u16>, Vec<u16>>::from_fn(3, 2, |x, y| {
        LumaA([x as u16 * 1_000, y as u16 * 30_000])
    });
    let files: [(Vec<u8>, DynamicImage); 3] = [
        (
            encode_with_density(&grey, ImageFormat::Png, density).unwrap(),
            grey.into(),
        ),
        (
            encode_with_density(&rgba, ImageFormat::Png, density).unwrap(),
            rgba.into(),
        ),
        (
            encode_with_density(&deep, ImageFormat::Png, density).unwrap(),
            deep.into(),
        ),
    ];
    for (file, passed_in) in files {
        assert_eq!(image::load_from_memory(&file).unwrap(), passed_in);
    }
}

#[rstest]
fn a_jpeg_equals_the_one_its_encoder_writes(density: Density) {
    let mut expected = Vec::new();
    let mut encoder = JpegEncoder::new(&mut expected);
    encoder.set_pixel_density(PixelDensity {
        density: (300, 72),
        unit: PixelDensityUnit::Inches,
    });
    encoder.encode_image(&picture()).unwrap();
    let file = encode_with_density(&picture(), ImageFormat::Jpeg, density).unwrap();
    assert_eq!(file, expected);
}

#[rstest]
fn a_png_field_follows_the_header_and_replaces_every_other(density: Density) {
    let text = chunk(b"tEXt", b"a\0b");
    let trailing = b"trailing".to_vec();
    let before = [
        phys(1, 1, 0),
        chunk(b"pHYs", &[1; 3]),
        text.clone(),
        idat(),
        phys(2, 2, 1),
        iend(),
        trailing.clone(),
    ];
    let after = [phys(11_811, 2_835, 1), text, idat(), iend(), trailing];
    let file = set_density(&png_file(&before), density).unwrap();
    assert_eq!(file, png_file(&after));
    assert_eq!(set_density(&file, density).unwrap(), file);
}

#[test]
fn only_the_field_of_a_jpeg_changes() {
    let exif = segment(0xE1, b"Exif\0\0");
    let file = set_density(
        &jpeg_file(&[exif.clone(), jfif(9, 0, 0)]),
        density(118, 40, Centimetre),
    )
    .unwrap();
    assert_eq!(file, jpeg_file(&[exif, jfif(2, 118, 40)]));
}

#[rstest]
#[case::no_jfif(jpeg_file(&[]), "MissingJfif")]
#[case::jpeg_field(jpeg_file(&[segment(0xE0, b"JFIF\0")]), "WrongLength { found: 5 }")]
#[case::png_end(png_file(&[idat()]), "Truncated")]
#[case::png_no_pixels(png_file(&[iend()]), "Malformed(\"no image data\")")]
#[case::png_body(png_file(&[b"\0\0\0\x09IDAT".to_vec()]), "Truncated")]
fn a_malformed_file_is_not_given_a_density(#[case] file: Vec<u8>, #[case] error: &str) {
    let refused = set_density(&file, density(300, 300, Inch)).unwrap_err();
    assert_eq!(format!("{refused:?}"), error);
}

#[rstest]
fn a_picture_the_codec_refuses_gives_its_error(density: Density) {
    let refused =
        encode_with_density(&RgbImage::new(0, 0), ImageFormat::Jpeg, density).unwrap_err();
    assert!(matches!(refused, DensityError::Encode(_)));
    assert_eq!(refused.to_string(), "the picture could not be encoded");
    assert!(refused.source().is_some());
}

/// The check value of CRC-32 and the checksum every `IEND` chunk carries.
#[rstest]
#[case(b"123456789", 0xCBF4_3926)]
#[case(b"IEND", 0xAE42_6082)]
fn checksums_are_those_of_png(#[case] bytes: &[u8], #[case] checksum: u32) {
    assert_eq!(super::png::crc32(bytes), checksum);
}

/// Fixed bytes, so that every platform of the pipeline has to give the same ones.
#[rstest]
#[case(ImageFormat::Png, 1_046_014_225)]
#[case(ImageFormat::Jpeg, 663_840_615)]
fn equal_inputs_give_the_same_bytes_everywhere(#[case] format: ImageFormat, #[case] checksum: u32) {
    let file = encode_with_density(&picture(), format, density(300, 72, Inch)).unwrap();
    assert_eq!(super::png::crc32(&file), checksum);
}

#[rstest]
#[case(DensityError::Truncated, "the file ends inside its header")]
#[case(DensityError::Malformed("IHDR"), "malformed file: IHDR")]
#[case(DensityError::WrongLength { found: 8 }, "the density field has a wrong length of 8 bytes")]
#[case(DensityError::BadUnit(7), "unknown density unit 7")]
#[case(DensityError::BadCrc, "the checksum of the density field is wrong")]
#[case(DensityError::Duplicate, "the file has more than one density field")]
#[case(DensityError::Zero, "a density of zero")]
#[case(
    DensityError::OutOfRange,
    "the format cannot hold a density this small or large"
)]
#[case(
    DensityError::MissingJfif,
    "the JPEG file has no JFIF header to hold a density"
)]
#[case(DensityError::UnsupportedFormat, "the format has no density field")]
fn errors_say_what_is_wrong(#[case] error: DensityError, #[case] text: &str) {
    assert_eq!(error.to_string(), text);
    assert!(error.source().is_none());
}
