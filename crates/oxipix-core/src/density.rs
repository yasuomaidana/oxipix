//! The physical pixel density recorded in an image file: the `pHYs` chunk of PNG and the JFIF header of JPEG.
//!
//! [`read_density`] looks at the header of a file and decodes no pixel. [`encode_with_density`] encodes a picture with
//! the codecs of the `image` crate and records a density; [`set_density`] records one in a file that is already encoded,
//! for callers who choose the quality or the compression themselves. Neither changes a pixel.
//!
//! The codecs are those enabled on the caller's own `image` dependency (features `png` and `jpeg`). [`read_density`]
//! and [`set_density`] need none.

mod error;
mod jpeg;
mod png;
#[cfg(test)]
mod tests;

use std::io::Cursor;
use std::ops::Deref;

use image::{EncodableLayout, ImageBuffer, ImageFormat, Pixel, PixelWithColorType};

pub use error::DensityError;

/// The length a [`Density`] counts pixels along.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DensityUnit {
    /// No length: the two values only give the aspect ratio of a pixel.
    Unknown,
    /// Pixels per inch.
    Inch,
    /// Pixels per centimetre.
    Centimetre,
    /// Pixels per metre.
    Metre,
}

/// A positive fraction in its lowest terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Ratio {
    numerator: u64,
    denominator: u64,
}

impl Ratio {
    fn new(numerator: u64, denominator: u64) -> Self {
        let (mut divisor, mut rest) = (numerator, denominator);
        while rest != 0 {
            (divisor, rest) = (rest, divisor % rest);
        }
        Self {
            numerator: numerator / divisor,
            denominator: denominator / divisor,
        }
    }

    /// The number above the line.
    pub fn numerator(self) -> u64 {
        self.numerator
    }

    /// The number below the line, never 0.
    pub fn denominator(self) -> u64 {
        self.denominator
    }

    /// The nearest whole number, halves away from zero.
    pub fn round(self) -> u64 {
        (2 * self.numerator + self.denominator) / (2 * self.denominator)
    }

    /// The nearest floating-point number.
    pub fn to_f64(self) -> f64 {
        self.numerator as f64 / self.denominator as f64
    }
}

/// How many pixels a file claims to have along a [`DensityUnit`], horizontally and vertically, exactly as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Density {
    x: u32,
    y: u32,
    unit: DensityUnit,
}

impl Density {
    /// A density of `x` pixels horizontally and `y` pixels vertically per `unit`.
    ///
    /// # Errors
    ///
    /// [`DensityError::Zero`] if either value is 0.
    pub fn new(x: u32, y: u32, unit: DensityUnit) -> Result<Self, DensityError> {
        if x == 0 || y == 0 {
            return Err(DensityError::Zero);
        }
        Ok(Self { x, y, unit })
    }

    /// The horizontal value.
    pub fn x(self) -> u32 {
        self.x
    }

    /// The vertical value.
    pub fn y(self) -> u32 {
        self.y
    }

    /// The unit of both values.
    pub fn unit(self) -> DensityUnit {
        self.unit
    }

    /// The exact horizontal and vertical pixels per inch, or `None` without a unit.
    ///
    /// A PNG file stores whole pixels per metre, so 300 pixels per inch read back as 299.9994. [`Ratio::round`] gives
    /// the whole number that was written.
    pub fn pixels_per_inch(self) -> Option<(Ratio, Ratio)> {
        self.converted([(1, 1), (127, 50), (127, 5_000)])
    }

    /// The exact horizontal and vertical pixels per metre, or `None` without a unit.
    pub fn pixels_per_metre(self) -> Option<(Ratio, Ratio)> {
        self.converted([(5_000, 127), (100, 1), (1, 1)])
    }

    /// What a file of `format` holds once this density is written to it, and so what [`read_density`] gives back.
    ///
    /// PNG holds whole pixels per metre up to 2^31 - 1. JPEG holds whole pixels per inch or per centimetre up to
    /// 65,535; pixels per metre are converted to pixels per inch. Values are rounded to the nearest whole number,
    /// halves away from zero. A density without a unit stays as it is.
    ///
    /// # Errors
    ///
    /// [`DensityError::OutOfRange`] if a value is too large for the format or rounds to 0, and
    /// [`DensityError::UnsupportedFormat`] for any other format.
    pub fn stored_in(self, format: ImageFormat) -> Result<Self, DensityError> {
        match format {
            ImageFormat::Png => self.rounded(self.pixels_per_metre(), DensityUnit::Metre, png::MAX),
            ImageFormat::Jpeg if self.unit == DensityUnit::Metre => {
                self.rounded(self.pixels_per_inch(), DensityUnit::Inch, jpeg::MAX)
            }
            ImageFormat::Jpeg => self.rounded(None, self.unit, jpeg::MAX),
            _ => Err(DensityError::UnsupportedFormat),
        }
    }

    /// Both values times the factor of their unit. The factors are those of an inch, a centimetre and a metre.
    fn converted(self, [inch, centimetre, metre]: [(u64, u64); 3]) -> Option<(Ratio, Ratio)> {
        let (numerator, denominator) = match self.unit {
            DensityUnit::Unknown => return None,
            DensityUnit::Inch => inch,
            DensityUnit::Centimetre => centimetre,
            DensityUnit::Metre => metre,
        };
        let scale = |value: u32| Ratio::new(u64::from(value) * numerator, denominator);
        Some((scale(self.x), scale(self.y)))
    }

    /// `converted` as whole numbers of `unit`, or this density as it is without one, if both values are in `1..=max`.
    fn rounded(
        self,
        converted: Option<(Ratio, Ratio)>,
        unit: DensityUnit,
        max: u32,
    ) -> Result<Self, DensityError> {
        let (x, y, unit) = match converted {
            Some((x, y)) => (x.round(), y.round(), unit),
            None => (u64::from(self.x), u64::from(self.y), self.unit),
        };
        let fit = |value: u64| {
            u32::try_from(value)
                .ok()
                .filter(|value| (1..=max).contains(value))
        };
        match (fit(x), fit(y)) {
            (Some(x), Some(y)) => Ok(Self { x, y, unit }),
            _ => Err(DensityError::OutOfRange),
        }
    }
}

/// The density recorded in the header of an image file, or `None` if it records none.
///
/// Reads the `pHYs` chunk of a PNG and the JFIF header of a JPEG, up to where the pixel data begins; every other format
/// has no density. The resolution in Exif data is a different field and is not read. Many JPEG encoders, the one of
/// `image` included, always write the field: without a density it says 1 to 1 with [`DensityUnit::Unknown`].
///
/// ```
/// use oxipix_core::density::read_density;
///
/// assert!(read_density(b"GIF89a")?.is_none());
/// # Ok::<(), oxipix_core::density::DensityError>(())
/// ```
///
/// # Errors
///
/// A PNG or JPEG file whose header is cut off or malformed, or whose density field has a wrong length, checksum or unit,
/// holds a 0 or appears twice.
pub fn read_density(file: &[u8]) -> Result<Option<Density>, DensityError> {
    match format_of(file) {
        Some((ImageFormat::Png, chunks)) => png::read(chunks),
        Some((_, segments)) => jpeg::read(segments),
        None => Ok(None),
    }
}

/// A copy of an encoded PNG or JPEG file that records `density`, in place of the one it had. All else stays as it is, the
/// pixel data included.
///
/// The file holds [`density.stored_in(format)`](Density::stored_in).
///
/// ```
/// use image::{ImageEncoder, codecs::png::{CompressionType, FilterType, PngEncoder}};
/// use oxipix_core::density::{Density, DensityUnit, read_density, set_density};
///
/// let mut file = Vec::new();
/// PngEncoder::new_with_quality(&mut file, CompressionType::Best, FilterType::Adaptive)
///     .write_image(&[0, 255], 2, 1, image::ExtendedColorType::L8)?;
/// let file = set_density(&file, Density::new(300, 300, DensityUnit::Inch)?)?;
/// assert_eq!(read_density(&file)?.unwrap().x(), 11_811);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// # Errors
///
/// Those of [`Density::stored_in`]; a file that is cut off or malformed; and [`DensityError::MissingJfif`] for a JPEG file
/// without a JFIF header. None is added, because it can change how a decoder reads the colours.
pub fn set_density(file: &[u8], density: Density) -> Result<Vec<u8>, DensityError> {
    match format_of(file) {
        Some((format @ ImageFormat::Png, chunks)) => png::write(chunks, density.stored_in(format)?),
        Some((format, segments)) => jpeg::write(segments, density.stored_in(format)?),
        None => Err(DensityError::UnsupportedFormat),
    }
}

/// Encodes a picture as PNG or JPEG with the default settings of `image` and records `density` in the file.
///
/// The codec has to be enabled on the caller's `image` dependency. The pixel types are those its encoder takes. For
/// another quality or compression, encode the picture with `image` and pass the file to [`set_density`].
///
/// ```
/// use image::{GrayImage, ImageFormat};
/// use oxipix_core::density::{Density, DensityUnit, encode_with_density, read_density};
///
/// let density = Density::new(300, 300, DensityUnit::Inch)?;
/// let file = encode_with_density(&GrayImage::new(8, 8), ImageFormat::Png, density)?;
/// let (x, _) = read_density(&file)?.unwrap().pixels_per_inch().unwrap();
/// assert_eq!((x.to_f64(), x.round()), (299.9994, 300));
/// # Ok::<(), oxipix_core::density::DensityError>(())
/// ```
///
/// # Errors
///
/// Those of [`Density::stored_in`], and [`DensityError::Encode`] if the encoder refuses the picture or is not enabled.
pub fn encode_with_density<P, C>(
    image: &ImageBuffer<P, C>,
    format: ImageFormat,
    density: Density,
) -> Result<Vec<u8>, DensityError>
where
    P: Pixel + PixelWithColorType,
    [P::Subpixel]: EncodableLayout,
    C: Deref<Target = [P::Subpixel]>,
{
    density.stored_in(format)?;
    let mut file = Cursor::new(Vec::new());
    image
        .write_to(&mut file, format)
        .map_err(DensityError::Encode)?;
    set_density(file.get_ref(), density)
}

/// The format of `file` and what follows its signature, if it is one that has a density field.
fn format_of(file: &[u8]) -> Option<(ImageFormat, &[u8])> {
    let png = file
        .strip_prefix(png::SIGNATURE)
        .map(|chunks| (ImageFormat::Png, chunks));
    png.or_else(|| {
        file.strip_prefix(jpeg::SIGNATURE)
            .map(|segments| (ImageFormat::Jpeg, segments))
    })
}

/// The first `length` bytes of `bytes` and the rest.
fn take(bytes: &[u8], length: usize) -> Result<(&[u8], &[u8]), DensityError> {
    bytes
        .split_at_checked(length)
        .ok_or(DensityError::Truncated)
}
