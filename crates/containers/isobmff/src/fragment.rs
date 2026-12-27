//! Movie fragments. A progressive sample table is not this path.
//!
//! `trun` data offsets are relative to the base in `tfhd`. Decode time starts
//! at `tfdt` when that box is present.

use crate::index::Sample;
use crate::legacy::Error;
use crate::limits::{MAX_FILE_SAMPLES, MAX_PACKET_BYTES, MAX_SAMPLES};
use crate::movie::Trex;
use crate::parse::{self, Reader};
use std::collections::BTreeMap;

const TFHD_BASE_DATA_OFFSET: u32 = 0x01;
const TFHD_STSD_ID: u32 = 0x02;
const TFHD_DEFAULT_DURATION: u32 = 0x08;
const TFHD_DEFAULT_SIZE: u32 = 0x10;
const TFHD_DEFAULT_FLAGS: u32 = 0x20;
const TFHD_DEFAULT_BASE_IS_MOOF: u32 = 0x02_0000;

const TRUN_DATA_OFFSET: u32 = 0x01;
const TRUN_FIRST_FLAGS: u32 = 0x04;
const TRUN_DURATION: u32 = 0x100;
const TRUN_SIZE: u32 = 0x200;
const TRUN_FLAGS: u32 = 0x400;
const TRUN_CTS: u32 = 0x800;
/// Any of these gives each sample of the run a row of its own.
const TRUN_ROWS: u32 = TRUN_DURATION | TRUN_SIZE | TRUN_FLAGS | TRUN_CTS;

/// How many times over the runs without rows may claim the bytes of the file.
/// Runs do not share bytes in an ordinary file; a few tracks may.
const RUN_PASSES: u64 = 4;

const SAMPLE_NON_SYNC: u32 = 0x0001_0000;
const SAMPLE_DEPENDS_YES: u32 = 0x0100_0000;

#[derive(Debug)]
pub struct SidxRef {
    pub track_id: u32,
    pub time: u64,
    pub offset: u64,
}

pub struct Tfra {
    pub track_id: u32,
    pub time: u64,
    pub moof_offset: u64,
}

pub struct FragmentSamples {
    pub track_id: u32,
    pub samples: Vec<Sample>,
}

/// What the runs without rows may still claim, and the samples one `moof` holds.
///
/// Such a run states any count of samples in sixteen bytes. Every sample has
/// at least one byte of media, so the size of the file bounds them.
pub struct RunAllowance {
    file_len: u64,
    left: u64,
    /// Samples in the `moof` being read.
    samples: u64,
}

impl RunAllowance {
    #[must_use]
    pub const fn new(file_len: u64) -> Self {
        Self {
            file_len,
            left: file_len.saturating_mul(RUN_PASSES),
            samples: 0,
        }
    }

    /// Count a run's samples before any is stored.
    fn hold(&mut self, count: u32) -> Result<(), Error> {
        self.samples = self.samples.saturating_add(u64::from(count));
        if self.samples > MAX_FILE_SAMPLES {
            return Err(Error::Limit {
                what: "samples",
                value: self.samples,
            });
        }
        Ok(())
    }

    fn take(&mut self, at: u64, claimed: u64) -> Result<(), Error> {
        if claimed > self.file_len || claimed > self.left {
            return Err(Error::HostileSize { at, claimed });
        }
        self.left -= claimed;
        Ok(())
    }
}

pub fn parse_sidx(payload: &[u8], after_box: u64) -> Result<Vec<SidxRef>, Error> {
    let mut reader = Reader::new(payload, 0);
    let version = reader.u8()?;
    reader.skip(3)?;
    let track_id = reader.u32()?;
    let _timescale = reader.u32()?;
    let (mut time, first_offset) = if version == 0 {
        (u64::from(reader.u32()?), u64::from(reader.u32()?))
    } else {
        (reader.u64()?, reader.u64()?)
    };
    reader.skip(2)?;
    let count = reader.u16()?;
    let mut offset = after_box
        .checked_add(first_offset)
        .ok_or(Error::HostileSize {
            at: after_box,
            claimed: first_offset,
        })?;
    let mut refs = Vec::new();
    for _ in 0..count {
        let word = reader.u32()?;
        let duration = reader.u32()?;
        let _sap = reader.u32()?;
        if word & 0x8000_0000 != 0 {
            return Err(Error::Unsupported {
                what: "sidx reference to another index",
            });
        }
        refs.push(SidxRef {
            track_id,
            time,
            offset,
        });
        let size = u64::from(word & 0x7fff_ffff);
        offset = offset.checked_add(size).ok_or(Error::HostileSize {
            at: offset,
            claimed: size,
        })?;
        time = time.saturating_add(u64::from(duration));
    }
    Ok(refs)
}

pub fn parse_mfra(payload: &[u8], budget: &mut u32) -> Result<Vec<Tfra>, Error> {
    let mut out = Vec::new();
    for atom in parse::atoms(payload, 0, budget)? {
        if atom.kind == *b"tfra" {
            out.extend(parse_tfra(atom.payload)?);
        }
    }
    Ok(out)
}

fn parse_tfra(payload: &[u8]) -> Result<Vec<Tfra>, Error> {
    let mut reader = Reader::new(payload, 0);
    let version = reader.u8()?;
    reader.skip(3)?;
    let track_id = reader.u32()?;
    let lengths = reader.u32()?;
    let traf_bytes = usize::try_from(((lengths >> 4) & 0x3) + 1).unwrap_or(1);
    let trun_bytes = usize::try_from(((lengths >> 2) & 0x3) + 1).unwrap_or(1);
    let sample_bytes = usize::try_from((lengths & 0x3) + 1).unwrap_or(1);
    let count = reader.u32()?;
    let mut rows = Vec::new();
    for _ in 0..count {
        let time = if version == 0 {
            u64::from(reader.u32()?)
        } else {
            reader.u64()?
        };
        let moof_offset = if version == 0 {
            u64::from(reader.u32()?)
        } else {
            reader.u64()?
        };
        reader.skip(traf_bytes)?;
        reader.skip(trun_bytes)?;
        reader.skip(sample_bytes)?;
        rows.push(Tfra {
            track_id,
            time,
            moof_offset,
        });
    }
    Ok(rows)
}

/// The samples of one `moof` for the tracks `next_dts` names. A fragment of
/// any other track only moves the place the next one's data starts.
pub fn parse_moof(
    payload: &[u8],
    moof_offset: u64,
    trex: &BTreeMap<u32, Trex>,
    next_dts: &[(u32, i64)],
    allowance: &mut RunAllowance,
    budget: &mut u32,
) -> Result<Vec<FragmentSamples>, Error> {
    let mut out: Vec<FragmentSamples> = Vec::new();
    let mut implicit = moof_offset;
    allowance.samples = 0;
    for atom in parse::atoms(payload, 0, budget)? {
        if atom.kind != *b"traf" {
            continue;
        }
        let Some(parsed) = parse_traf(
            atom.payload,
            moof_offset,
            &mut implicit,
            trex,
            next_dts,
            allowance,
            budget,
        )?
        else {
            continue;
        };
        if let Some(slot) = out.iter_mut().find(|row| row.track_id == parsed.track_id) {
            if u64::try_from(slot.samples.len()).unwrap_or(u64::MAX)
                + u64::try_from(parsed.samples.len()).unwrap_or(0)
                > MAX_SAMPLES
            {
                return Err(Error::Limit {
                    what: "samples",
                    value: MAX_SAMPLES,
                });
            }
            slot.samples.extend(parsed.samples);
        } else {
            out.push(parsed);
        }
    }
    Ok(out)
}

fn parse_traf(
    payload: &[u8],
    moof_offset: u64,
    implicit: &mut u64,
    trex: &BTreeMap<u32, Trex>,
    next_dts: &[(u32, i64)],
    allowance: &mut RunAllowance,
    budget: &mut u32,
) -> Result<Option<FragmentSamples>, Error> {
    let children = parse::atoms(payload, 0, budget)?;
    let Some(tfhd) = children.iter().find(|atom| atom.kind == *b"tfhd") else {
        return Err(Error::Missing { what: "tfhd" });
    };
    let header = parse_tfhd(tfhd.payload, moof_offset, trex)?;
    let next = next_dts
        .iter()
        .find(|(id, _)| *id == header.track_id)
        .map(|(_, dts)| *dts);
    let base_time = children
        .iter()
        .find(|atom| atom.kind == *b"tfdt")
        .map(|atom| parse_tfdt(atom.payload))
        .transpose()?
        .or(next)
        .unwrap_or(0);
    if next.is_none() {
        for atom in children.iter().filter(|atom| atom.kind == *b"trun") {
            skip_trun(atom.payload, &header, implicit)?;
        }
        return Ok(None);
    }
    let mut dts = base_time;
    let mut samples = Vec::new();
    for atom in children.iter().filter(|atom| atom.kind == *b"trun") {
        let run = parse_trun(atom.payload, &header, implicit, &mut dts, allowance)?;
        samples.extend(run);
        if u64::try_from(samples.len()).unwrap_or(u64::MAX) > MAX_SAMPLES {
            return Err(Error::Limit {
                what: "samples",
                value: MAX_SAMPLES,
            });
        }
    }
    Ok(Some(FragmentSamples {
        track_id: header.track_id,
        samples,
    }))
}

struct Tfhd {
    track_id: u32,
    base: u64,
    duration: u32,
    size: u32,
    flags: u32,
    base_is_explicit: bool,
}

fn parse_tfhd(payload: &[u8], moof_offset: u64, trex: &BTreeMap<u32, Trex>) -> Result<Tfhd, Error> {
    if payload.len() < 8 {
        return Err(Error::Truncated { at: 0, needed: 8 });
    }
    let flags = u32::from_be_bytes([0, payload[1], payload[2], payload[3]]);
    let mut reader = Reader::new(&payload[4..], 0);
    let track_id = reader.u32()?;
    let defaults = trex.get(&track_id);
    let base = if flags & TFHD_BASE_DATA_OFFSET != 0 {
        reader.u64()?
    } else {
        moof_offset
    };
    if flags & TFHD_STSD_ID != 0 {
        reader.u32()?;
    }
    let duration = if flags & TFHD_DEFAULT_DURATION != 0 {
        reader.u32()?
    } else {
        defaults.map(|row| row.duration).unwrap_or(0)
    };
    let size = if flags & TFHD_DEFAULT_SIZE != 0 {
        reader.u32()?
    } else {
        defaults.map(|row| row.size).unwrap_or(0)
    };
    let sample_flags = if flags & TFHD_DEFAULT_FLAGS != 0 {
        reader.u32()?
    } else {
        defaults.map(|row| row.flags).unwrap_or(0)
    };
    Ok(Tfhd {
        track_id,
        base,
        duration,
        size,
        flags: sample_flags,
        base_is_explicit: flags & (TFHD_BASE_DATA_OFFSET | TFHD_DEFAULT_BASE_IS_MOOF) != 0,
    })
}

fn parse_tfdt(payload: &[u8]) -> Result<i64, Error> {
    let mut reader = Reader::new(payload, 0);
    let version = reader.u8()?;
    reader.skip(3)?;
    let time = if version == 0 {
        u64::from(reader.u32()?)
    } else {
        reader.u64()?
    };
    i64::try_from(time).map_err(|_| Error::Limit {
        what: "fragment time",
        value: time,
    })
}

/// The fields before the rows of a `trun`.
struct Trun<'a> {
    version: u8,
    flags: u32,
    count: u32,
    first_flags: u32,
    /// Where the first sample's bytes are.
    start: u64,
    rows: Reader<'a>,
}

fn open_trun<'a>(payload: &'a [u8], header: &Tfhd, implicit: u64) -> Result<Trun<'a>, Error> {
    if payload.len() < 8 {
        return Err(Error::Truncated { at: 0, needed: 8 });
    }
    let version = payload[0];
    let flags = u32::from_be_bytes([0, payload[1], payload[2], payload[3]]);
    let mut reader = Reader::new(&payload[4..], 0);
    let count = reader.u32()?;
    if u64::from(count) > MAX_SAMPLES {
        return Err(Error::Limit {
            what: "samples",
            value: u64::from(count),
        });
    }
    let data_offset = if flags & TRUN_DATA_OFFSET != 0 {
        Some(reader.i32()?)
    } else {
        None
    };
    let first_flags = if flags & TRUN_FIRST_FLAGS != 0 {
        reader.u32()?
    } else {
        header.flags
    };
    let start = if let Some(delta) = data_offset {
        add_delta(header.base, delta)?
    } else if header.base_is_explicit {
        header.base
    } else {
        implicit
    };
    Ok(Trun {
        version,
        flags,
        count,
        first_flags,
        start,
        rows: reader,
    })
}

/// Refuse a sample no packet can hold, and one with no bytes.
fn check_size(size: u32) -> Result<(), Error> {
    if u64::from(size) > MAX_PACKET_BYTES {
        return Err(Error::Limit {
            what: "packet",
            value: u64::from(size),
        });
    }
    if size == 0 {
        return Err(Error::Unsupported {
            what: "empty fragment sample",
        });
    }
    Ok(())
}

/// Move `implicit` past the data of a run whose samples nothing reads.
fn skip_trun(payload: &[u8], header: &Tfhd, implicit: &mut u64) -> Result<(), Error> {
    let mut run = open_trun(payload, header, *implicit)?;
    let mut bytes = 0u64;
    if run.flags & TRUN_SIZE == 0 {
        if run.count > 0 {
            check_size(header.size)?;
        }
        bytes = u64::from(run.count).saturating_mul(u64::from(header.size));
    } else {
        let before = if run.flags & TRUN_DURATION != 0 { 4 } else { 0 };
        let after = [TRUN_FLAGS, TRUN_CTS]
            .iter()
            .filter(|flag| run.flags & **flag != 0)
            .count()
            * 4;
        for _ in 0..run.count {
            run.rows.skip(before)?;
            let size = run.rows.u32()?;
            check_size(size)?;
            run.rows.skip(after)?;
            bytes = bytes.saturating_add(u64::from(size));
        }
    }
    *implicit = run.start.checked_add(bytes).ok_or(Error::HostileSize {
        at: run.start,
        claimed: bytes,
    })?;
    Ok(())
}

fn parse_trun(
    payload: &[u8],
    header: &Tfhd,
    implicit: &mut u64,
    dts: &mut i64,
    allowance: &mut RunAllowance,
) -> Result<Vec<Sample>, Error> {
    let Trun {
        version,
        flags,
        count,
        first_flags,
        start: mut cursor,
        rows: mut reader,
    } = open_trun(payload, header, *implicit)?;
    allowance.hold(count)?;
    if flags & TRUN_ROWS == 0 {
        let claimed = u64::from(count).saturating_mul(u64::from(header.size));
        allowance.take(cursor, claimed)?;
    }
    let mut samples = Vec::new();
    for index in 0..count {
        let duration = if flags & TRUN_DURATION != 0 {
            reader.u32()?
        } else {
            header.duration
        };
        let size = if flags & TRUN_SIZE != 0 {
            reader.u32()?
        } else {
            header.size
        };
        let sample_flags = if flags & TRUN_FLAGS != 0 {
            reader.u32()?
        } else if index == 0 {
            first_flags
        } else {
            header.flags
        };
        let cts = if flags & TRUN_CTS != 0 {
            if version == 0 {
                i64::from(reader.u32()?)
            } else {
                i64::from(reader.i32()?)
            }
        } else {
            0
        };
        check_size(size)?;
        let Some(pts) = dts.checked_add(cts) else {
            return Err(Error::Limit {
                what: "presentation time",
                value: u64::from(index),
            });
        };
        samples.push(Sample {
            offset: cursor,
            size,
            dts: *dts,
            pts,
            duration,
            keyframe: sample_flags & (SAMPLE_NON_SYNC | SAMPLE_DEPENDS_YES) == 0,
        });
        cursor = cursor
            .checked_add(u64::from(size))
            .ok_or(Error::HostileSize {
                at: cursor,
                claimed: u64::from(size),
            })?;
        *dts = dts.checked_add(i64::from(duration)).ok_or(Error::Limit {
            what: "decode time",
            value: u64::from(index),
        })?;
    }
    *implicit = cursor;
    Ok(samples)
}

fn add_delta(base: u64, delta: i32) -> Result<u64, Error> {
    if delta >= 0 {
        base.checked_add(u64::from(u32::try_from(delta).unwrap_or(0)))
            .ok_or(Error::HostileSize {
                at: base,
                claimed: u64::try_from(delta).unwrap_or(0),
            })
    } else {
        base.checked_sub(u64::from(delta.unsigned_abs()))
            .ok_or(Error::HostileSize {
                at: base,
                claimed: u64::from(delta.unsigned_abs()),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::{RunAllowance, parse_sidx};
    use crate::legacy::Error;

    #[test]
    fn the_tracks_of_one_moof_share_a_sample_limit() {
        let mut allowance = RunAllowance::new(u64::MAX);
        allowance.hold(4_000_000).unwrap();
        allowance.hold(4_000_000).unwrap();
        assert_eq!(
            allowance.hold(1),
            Err(Error::Limit {
                what: "samples",
                value: 8_000_001
            })
        );
    }

    #[test]
    fn sidx_version_0_locates_the_reference_and_rejects_a_nested_index() {
        let mut payload = Vec::new();
        payload.extend_from_slice(&[0, 0, 0, 0]);
        payload.extend_from_slice(&1u32.to_be_bytes());
        payload.extend_from_slice(&1_000u32.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes());
        payload.extend_from_slice(&8u32.to_be_bytes());
        payload.extend_from_slice(&0u16.to_be_bytes());
        payload.extend_from_slice(&1u16.to_be_bytes());
        payload.extend_from_slice(&100u32.to_be_bytes());
        payload.extend_from_slice(&1_000u32.to_be_bytes());
        payload.extend_from_slice(&0u32.to_be_bytes());
        let refs = parse_sidx(&payload, 40).expect("sidx");
        assert_eq!(refs.len(), 1);
        assert_eq!(refs[0].track_id, 1);
        assert_eq!(refs[0].time, 0);
        assert_eq!(refs[0].offset, 48);

        payload[24] = 0x80;
        let err = parse_sidx(&payload, 40).expect_err("nested");
        assert_eq!(
            err,
            Error::Unsupported {
                what: "sidx reference to another index"
            }
        );
    }
}
