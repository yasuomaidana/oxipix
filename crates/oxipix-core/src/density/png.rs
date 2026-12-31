//! The `pHYs` chunk of PNG files. The `png` crate drops a malformed one without a word, so the chunks are walked here.

use super::{Density, DensityError, DensityUnit, take};

pub(super) const SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

/// The largest four-byte integer PNG allows.
pub(super) const MAX: u32 = i32::MAX as u32;

const FIELD: &[u8; 4] = b"pHYs";
const FIELD_LENGTH: usize = 9;

/// The length and the name in front of the data of a chunk.
struct Head<'a> {
    length: usize,
    kind: &'a [u8],
}

/// The next chunk of a file. The first one has to be `IHDR`, and no other.
fn head(chunks: &[u8], first: bool) -> Result<Head<'_>, DensityError> {
    let (head, _) = take(chunks, 8)?;
    let (length, kind) = (be_u32(head), &head[4..]);
    if !kind.iter().all(u8::is_ascii_alphabetic) {
        return Err(DensityError::Malformed("chunk name"));
    }
    if length > MAX {
        return Err(DensityError::Malformed("chunk length"));
    }
    if (kind == b"IHDR") != first || (first && length != 13) {
        return Err(DensityError::Malformed("IHDR"));
    }
    Ok(Head {
        length: length as usize,
        kind,
    })
}

/// The whole next chunk, from its length to its checksum, and the chunks after it.
fn split<'a>(chunks: &'a [u8], head: &Head<'_>) -> Result<(&'a [u8], &'a [u8]), DensityError> {
    // At most 2^31 + 11, which fits `usize` everywhere.
    take(chunks, head.length + 12)
}

pub(super) fn read(mut chunks: &[u8]) -> Result<Option<Density>, DensityError> {
    let (mut found, mut first) = (None, true);
    loop {
        let head = head(chunks, first)?;
        match head.kind {
            b"IDAT" => return Ok(found),
            b"IEND" => return Err(DensityError::Malformed("no image data")),
            _ => {}
        }
        if head.kind == FIELD {
            let field = parse(chunks, &head)?;
            if found.replace(field).is_some() {
                return Err(DensityError::Duplicate);
            }
        }
        (chunks, first) = (split(chunks, &head)?.1, false);
    }
}

fn parse(chunks: &[u8], head: &Head<'_>) -> Result<Density, DensityError> {
    if head.length != FIELD_LENGTH {
        return Err(DensityError::WrongLength { found: head.length });
    }
    let (chunk, _) = split(chunks, head)?;
    let (data, checksum) = chunk[4..].split_at(4 + FIELD_LENGTH);
    if crc32(data) != be_u32(checksum) {
        return Err(DensityError::BadCrc);
    }
    let unit = match data[12] {
        0 => DensityUnit::Unknown,
        1 => DensityUnit::Metre,
        unit => return Err(DensityError::BadUnit(unit)),
    };
    Density::new(be_u32(&data[4..]), be_u32(&data[8..]), unit)
}

/// The file with `density` right after `IHDR` and without any other density, wherever it was.
pub(super) fn write(mut chunks: &[u8], density: Density) -> Result<Vec<u8>, DensityError> {
    let field = field(density);
    let mut file = Vec::with_capacity(SIGNATURE.len() + chunks.len() + field.len());
    file.extend_from_slice(SIGNATURE);
    let (mut first, mut has_pixels) = (true, false);
    loop {
        let head = head(chunks, first)?;
        let (chunk, rest) = split(chunks, &head)?;
        if head.kind != FIELD {
            file.extend_from_slice(chunk);
        }
        if first {
            file.extend_from_slice(&field);
        }
        has_pixels |= head.kind == b"IDAT";
        (chunks, first) = (rest, false);
        if head.kind == b"IEND" {
            break;
        }
    }
    if !has_pixels {
        return Err(DensityError::Malformed("no image data"));
    }
    file.extend_from_slice(chunks);
    Ok(file)
}

/// The whole chunk, with its length and checksum.
fn field(density: Density) -> Vec<u8> {
    let mut chunk = Vec::with_capacity(FIELD_LENGTH + 12);
    chunk.extend_from_slice(&(FIELD_LENGTH as u32).to_be_bytes());
    chunk.extend_from_slice(FIELD);
    chunk.extend_from_slice(&density.x.to_be_bytes());
    chunk.extend_from_slice(&density.y.to_be_bytes());
    chunk.push(u8::from(density.unit != DensityUnit::Unknown));
    let checksum = crc32(&chunk[4..]);
    chunk.extend_from_slice(&checksum.to_be_bytes());
    chunk
}

/// The first four bytes as a number. `bytes` has at least four.
fn be_u32(bytes: &[u8]) -> u32 {
    bytes[..4]
        .iter()
        .fold(0, |value, &byte| (value << 8) | u32::from(byte))
}

/// The checksum of PNG chunks (CRC-32 of ISO 3309).
pub(super) fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |crc, &byte| {
        (0..8).fold(crc ^ u32::from(byte), |crc, _| {
            (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg())
        })
    })
}
