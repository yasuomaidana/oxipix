//! The density of the JFIF header of JPEG files.

use super::{Density, DensityError, DensityUnit, take};

/// The start-of-image marker.
pub(super) const SIGNATURE: &[u8] = b"\xFF\xD8";

/// The field has two bytes per value.
pub(super) const MAX: u32 = u16::MAX as u32;

const APP0: u8 = 0xE0;
const START_OF_SCAN: u8 = 0xDA;
const NAME: &[u8] = b"JFIF\0";
/// Name, version, unit, two densities and the size of a thumbnail. The pixels of the thumbnail follow.
const MIN_LENGTH: usize = 14;
/// Where the unit is, after the name and the version. The densities follow it.
const UNIT: usize = 7;

/// A marker, its data and what follows it. The data is empty for the start of a scan, where the header ends.
type Segment<'a> = (u8, &'a [u8], &'a [u8]);

fn segment(file: &[u8]) -> Result<Segment<'_>, DensityError> {
    // A marker is 0xFF and its code, with any number of 0xFF in front of the code.
    let fill = file.iter().take_while(|&&byte| byte == 0xFF).count();
    let &marker = file.get(fill).ok_or(DensityError::Truncated)?;
    // 0x00 and 0x01 and the restart, start and end marks have no data and no place in front of a scan.
    if fill == 0 || matches!(marker, 0x00 | 0x01 | 0xD0..=0xD9) {
        return Err(DensityError::Malformed("marker"));
    }
    let rest = &file[fill + 1..];
    if marker == START_OF_SCAN {
        return Ok((marker, &[], rest));
    }
    let (length, rest) = take(rest, 2)?;
    let length = usize::from(u16::from_be_bytes([length[0], length[1]]));
    let length = length
        .checked_sub(2)
        .ok_or(DensityError::Malformed("segment length"))?;
    let (data, rest) = take(rest, length)?;
    Ok((marker, data, rest))
}

/// Where the JFIF header is in `segments`, without its marker and length.
fn find(segments: &[u8]) -> Result<Option<usize>, DensityError> {
    let (mut found, mut left) = (None, segments);
    loop {
        let (marker, data, rest) = segment(left)?;
        if marker == START_OF_SCAN {
            return Ok(found);
        }
        if marker == APP0 && data.starts_with(NAME) {
            if data.len() < MIN_LENGTH {
                return Err(DensityError::WrongLength { found: data.len() });
            }
            if found
                .replace(segments.len() - rest.len() - data.len())
                .is_some()
            {
                return Err(DensityError::Duplicate);
            }
        }
        left = rest;
    }
}

pub(super) fn read(segments: &[u8]) -> Result<Option<Density>, DensityError> {
    find(segments)?
        .map(|at| parse(&segments[at + UNIT..]))
        .transpose()
}

fn parse(field: &[u8]) -> Result<Density, DensityError> {
    let unit = match field[0] {
        0 => DensityUnit::Unknown,
        1 => DensityUnit::Inch,
        2 => DensityUnit::Centimetre,
        unit => return Err(DensityError::BadUnit(unit)),
    };
    let value = |at: usize| u32::from(u16::from_be_bytes([field[at], field[at + 1]]));
    Density::new(value(1), value(3), unit)
}

/// The file with `density` in its JFIF header. The values fit two bytes: see [`Density::stored_in`].
pub(super) fn write(segments: &[u8], density: Density) -> Result<Vec<u8>, DensityError> {
    let at = find(segments)?.ok_or(DensityError::MissingJfif)?;
    let unit = match density.unit {
        DensityUnit::Unknown => 0,
        DensityUnit::Centimetre => 2,
        _ => 1,
    };
    let mut file = [SIGNATURE, segments].concat();
    let field = &mut file[SIGNATURE.len() + at + UNIT..];
    field[0] = unit;
    field[1..3].copy_from_slice(&(density.x as u16).to_be_bytes());
    field[3..5].copy_from_slice(&(density.y as u16).to_be_bytes());
    Ok(file)
}
