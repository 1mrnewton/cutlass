//! A zip archive's entries, found through its central directory (zip64
//! records too, for checkpoints past 4 GB). Only stored entries are
//! read: `torch.save` never compresses, and a compressed entry is an
//! error rather than a dependency on an inflater.

use std::collections::BTreeMap;

use super::Reader;
use crate::MlError;

const END: u32 = 0x0605_4b50;
const END64: u32 = 0x0606_4b50;
const LOCATOR64: u32 = 0x0706_4b50;
const CENTRAL: u32 = 0x0201_4b50;
const LOCAL: u32 = 0x0403_4b50;
/// The end record's fixed size, and the most a comment can add to it.
const END_SIZE: usize = 22;
const COMMENT: usize = 0xffff;
/// A 32-bit field that says "see the zip64 record".
const FULL: u32 = u32::MAX;

/// Each entry's name and bytes.
pub(super) fn entries(bytes: &[u8]) -> Result<BTreeMap<String, &[u8]>, MlError> {
    let end = find_end(bytes)?;
    let mut r = at(bytes, end)?;
    r.take(4 + 2 + 2 + 2)?;
    let mut count = u64::from(r.u16()?);
    r.take(4)?;
    let mut directory = u64::from(r.u32()?);
    if count == u64::from(u16::MAX) || directory == u64::from(FULL) {
        let mut locator = at(bytes, end.checked_sub(20).ok_or(MlError::File)?)?;
        if locator.u32()? != LOCATOR64 {
            return Err(MlError::File);
        }
        locator.take(4)?;
        let mut record = at(bytes, Reader::length(locator.u64()?)?)?;
        if record.u32()? != END64 {
            return Err(MlError::File);
        }
        record.take(8 + 2 + 2 + 4 + 4 + 8)?;
        count = record.u64()?;
        record.take(8)?;
        directory = record.u64()?;
    }
    let mut r = at(bytes, Reader::length(directory)?)?;
    let mut found = BTreeMap::new();
    for _ in 0..count {
        let (name, data) = entry(bytes, &mut r)?;
        found.insert(name, data);
    }
    Ok(found)
}

/// One central directory record and the bytes it points to.
fn entry<'a>(bytes: &'a [u8], r: &mut Reader<'a>) -> Result<(String, &'a [u8]), MlError> {
    if r.u32()? != CENTRAL {
        return Err(MlError::File);
    }
    r.take(2 + 2 + 2)?;
    let method = r.u16()?;
    r.take(2 + 2 + 4)?;
    let mut packed = u64::from(r.u32()?);
    let mut size = u64::from(r.u32()?);
    let name_length = usize::from(r.u16()?);
    let extra_length = usize::from(r.u16()?);
    let comment_length = usize::from(r.u16()?);
    r.take(2 + 2 + 4)?;
    let mut local = u64::from(r.u32()?);
    let name = String::from_utf8_lossy(r.take(name_length)?).into_owned();
    let mut extra = Reader::new(r.take(extra_length)?);
    r.take(comment_length)?;
    // The zip64 field holds, in order, each value that was too big.
    while let (Ok(id), Ok(length)) = (extra.u16(), extra.u16()) {
        let mut field = Reader::new(extra.take(usize::from(length))?);
        if id != 1 {
            continue;
        }
        for value in [&mut size, &mut packed, &mut local] {
            if *value == u64::from(FULL) {
                *value = field.u64()?;
            }
        }
    }
    if method != 0 || packed != size {
        return Err(MlError::File);
    }
    let mut header = at(bytes, Reader::length(local)?)?;
    if header.u32()? != LOCAL {
        return Err(MlError::File);
    }
    header.take(2 + 2 + 2 + 2 + 2 + 4 + 4 + 4)?;
    let skip = usize::from(header.u16()?) + usize::from(header.u16()?);
    header.take(skip)?;
    let data = header.take(Reader::length(size)?)?;
    Ok((name, data))
}

/// Where the end of central directory record starts: the last one, as a
/// comment could hold the signature.
fn find_end(bytes: &[u8]) -> Result<usize, MlError> {
    let last = bytes.len().checked_sub(END_SIZE).ok_or(MlError::File)?;
    let first = last.saturating_sub(COMMENT);
    (first..=last)
        .rev()
        .find(|&at| bytes.get(at..at + 4) == Some(&END.to_le_bytes()[..]))
        .ok_or(MlError::File)
}

fn at(bytes: &[u8], offset: usize) -> Result<Reader<'_>, MlError> {
    let mut reader = Reader::new(bytes);
    reader.take(offset)?;
    Ok(reader)
}
