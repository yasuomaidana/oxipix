use std::error::Error;
use std::fmt;

use image::ImageError;

/// Why a density could not be read, made or written.
#[derive(Debug)]
#[non_exhaustive]
pub enum DensityError {
    /// The file ends before its pixel data begins, or, when writing, before the file is complete.
    Truncated,
    /// The structure of the file is broken; the text names the part.
    Malformed(&'static str),
    /// The density field has a wrong length.
    WrongLength {
        /// Its length in bytes.
        found: usize,
    },
    /// The density field has a unit the format does not define.
    BadUnit(u8),
    /// The checksum of the density field does not match.
    BadCrc,
    /// The header has more than one density field.
    Duplicate,
    /// A horizontal or vertical density of 0.
    Zero,
    /// The format cannot hold the value: it is too large, or rounds to 0.
    OutOfRange,
    /// The JPEG file has no JFIF header to record a density in.
    MissingJfif,
    /// The format has no density field this module writes.
    UnsupportedFormat,
    /// The encoder of `image` failed, or is not enabled.
    Encode(ImageError),
}

impl fmt::Display for DensityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Malformed(part) => write!(f, "malformed file: {part}"),
            Self::WrongLength { found } => {
                write!(f, "the density field has a wrong length of {found} bytes")
            }
            Self::BadUnit(unit) => write!(f, "unknown density unit {unit}"),
            Self::Encode(_) => f.write_str("the picture could not be encoded"),
            Self::Truncated => f.write_str("the file ends inside its header"),
            Self::BadCrc | Self::Duplicate | Self::Zero => f.write_str(self.field_text()),
            Self::OutOfRange | Self::MissingJfif | Self::UnsupportedFormat => {
                f.write_str(self.format_text())
            }
        }
    }
}

impl DensityError {
    /// What is wrong with the values of a density field.
    fn field_text(&self) -> &'static str {
        match self {
            Self::BadCrc => "the checksum of the density field is wrong",
            Self::Duplicate => "the file has more than one density field",
            _ => "a density of zero",
        }
    }

    /// What a format cannot do.
    fn format_text(&self) -> &'static str {
        match self {
            Self::OutOfRange => "the format cannot hold a density this small or large",
            Self::MissingJfif => "the JPEG file has no JFIF header to hold a density",
            _ => "the format has no density field",
        }
    }
}

impl Error for DensityError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Encode(error) => Some(error),
            _ => None,
        }
    }
}
