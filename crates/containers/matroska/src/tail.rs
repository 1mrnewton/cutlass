//! The DiscardPadding at the end of each track, read once at open.
//!
//! A track's trailing padding is the DiscardPadding of its last block
//! (RFC 9559, section 5.1.3.5.8), so the demuxer reads the block headers of
//! the file's last cue point's Cluster and what follows it, skipping frame
//! bytes, and keeps each track's last block's padding. A file without Cues
//! is not walked: finding its last Cluster would mean walking them all.

use std::io::{Read, Seek};

use crate::demux::{CueState, MatroskaDemux};
use crate::ebml::{self, Size};
use crate::error::Result;
use crate::ids;
use crate::limits::MAX_TAIL_BLOCKS;

impl<R: Read + Seek> MatroskaDemux<R> {
    /// Each track's DiscardPadding in nanoseconds, from its last block, for
    /// the tracks whose last block has one. Empty when the file has no Cues
    /// or the walk ran into something it could not read.
    pub(crate) fn end_padding(&mut self) -> Vec<(u64, u64)> {
        self.load_cues();
        let CueState::Loaded(cues) = &self.cues else {
            return Vec::new();
        };
        let Some(last) = cues.iter().map(|cue| cue.cluster).max() else {
            return Vec::new();
        };
        let Some(start) = self.segment_data.checked_add(last) else {
            return Vec::new();
        };
        let mut found = Vec::new();
        match self.walk_tail(start, &mut found) {
            Ok(()) => found
                .into_iter()
                .filter(|(_, padding)| *padding > 0)
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    /// Walks element headers from `start` to the end of the Segment. A
    /// Cluster is entered whatever its size, since its children's IDs are
    /// not top-level IDs; any other element of known size is skipped.
    fn walk_tail(&mut self, start: u64, found: &mut Vec<(u64, u64)>) -> Result<()> {
        self.source.seek(start)?;
        let mut blocks = 0_u32;
        while blocks < MAX_TAIL_BLOCKS {
            if self
                .segment_end
                .is_some_and(|end| self.source.position() >= end)
            {
                return Ok(());
            }
            let Some(header) = self.source.header()? else {
                return Ok(());
            };
            let size = match (header.id, header.size) {
                (ids::CLUSTER, _) => continue,
                (ids::EBML | ids::SEGMENT, _) => return Ok(()),
                (_, Size::Known(size)) => size,
                (_, Size::Unknown) => return Ok(()),
            };
            let end = header
                .end()
                .ok_or(crate::error::Error::malformed("element size overflows"))?;
            let (track, padding) = match header.id {
                ids::SIMPLE_BLOCK => (self.block_head(size)?.track, 0),
                ids::BLOCK_GROUP => self.group_padding(end)?,
                _ => {
                    self.source.seek(end)?;
                    continue;
                }
            };
            self.source.seek(end)?;
            blocks += 1;
            // Only the file's own tracks: blocks that each name another one
            // would make every look through `found` longer than the last.
            match found.iter_mut().find(|(number, _)| *number == track) {
                Some(entry) => entry.1 = padding,
                None if self.track_index(track).is_some() => found.push((track, padding)),
                None => {}
            }
        }
        // Too many blocks after the last cue point to be sure which is last.
        found.clear();
        Ok(())
    }

    /// The track and DiscardPadding of the BlockGroup whose data ends at
    /// `end`. A negative padding counts as none.
    fn group_padding(&mut self, end: u64) -> Result<(u64, u64)> {
        let mut track = None;
        let mut padding = 0;
        while self.source.position() < end {
            let Some(child) = self.source.header()? else {
                break;
            };
            let Some(child_end) = child.end().filter(|child_end| *child_end <= end) else {
                return Err(crate::error::Error::malformed(
                    "BlockGroup child runs past the group",
                ));
            };
            let child_size = child_end - child.data;
            match child.id {
                ids::BLOCK if track.is_none() => track = Some(self.block_head(child_size)?.track),
                ids::DISCARD_PADDING => {
                    let data = self.source.bytes(child_size, 8)?;
                    padding = u64::try_from(ebml::int(child.id, &data)?).unwrap_or(0);
                }
                _ => {}
            }
            self.source.seek(child_end)?;
        }
        let track = track.ok_or(crate::error::Error::malformed("BlockGroup has no Block"))?;
        Ok((track, padding))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::*;

    fn element(id: u32, data: &[u8]) -> Vec<u8> {
        let mut out = id.to_be_bytes()[4 - ebml::id_width(id)..].to_vec();
        out.push(0x40 | u8::try_from(data.len() >> 8).unwrap());
        out.push(u8::try_from(data.len() & 0xFF).unwrap());
        out.extend_from_slice(data);
        out
    }

    #[test]
    fn blocks_of_tracks_the_file_does_not_have_are_not_kept() {
        let track = [
            element(ids::TRACK_NUMBER, &[1]),
            element(ids::TRACK_UID, &[1]),
            element(ids::TRACK_TYPE, &[2]),
            element(ids::CODEC_ID, b"A_MPEG/L3"),
        ]
        .concat();
        let tracks = element(ids::TRACKS, &element(ids::TRACK_ENTRY, &track));
        let cues = |cluster: usize| {
            let position = [u8::try_from(cluster).unwrap()];
            let positions = [
                element(ids::CUE_TRACK, &[1]),
                element(ids::CUE_CLUSTER_POSITION, &position),
            ]
            .concat();
            let point = [
                element(ids::CUE_TIME, &[0]),
                element(ids::CUE_TRACK_POSITIONS, &positions),
            ]
            .concat();
            element(ids::CUES, &element(ids::CUE_POINT, &point))
        };
        let mut blocks = element(ids::TIMESTAMP, &[0]);
        for number in 1..=100 {
            let group = [
                element(ids::BLOCK, &[0x80 | number, 0, 0, 0, 7]),
                element(ids::DISCARD_PADDING, &[number]),
            ]
            .concat();
            blocks.extend(element(ids::BLOCK_GROUP, &group));
        }
        let at = tracks.len() + cues(0).len();
        let segment = [tracks, cues(at), element(ids::CLUSTER, &blocks)].concat();
        let header = element(ids::EBML, &element(ids::DOC_TYPE, b"matroska"));
        let bytes = [header, element(ids::SEGMENT, &segment)].concat();
        let length = bytes.len() as u64;
        let mut demux = MatroskaDemux::open(Cursor::new(bytes), length).unwrap();
        assert_eq!(demux.end_padding(), [(1, 1)]);
    }
}
