//! Elementary streams: from PES payloads to access units.
//!
//! A PES payload may hold several access units, part of one, or one and a
//! half. Each kind of stream finds its own access-unit boundaries in the
//! bitstream. The PES timestamps follow H.222.0 clause 2.4.3.7: a PTS
//! belongs to the first access unit that starts in that PES packet. An
//! audio frame that starts in a PES packet without a timestamp of its own
//! is timed from the frame before it and that frame's sample count; a video
//! access unit in that place has no timestamp.
//!
//! Only what framing needs is read from the bitstream: start codes, unit
//! types, the slice-header fields that tell one picture from the next,
//! keyframes, the picture size, and the audio rate and channels. Decoding
//! stays in the codec crates.

pub mod ac3;
pub mod adts;
pub mod audio;
pub mod bits;
pub mod h264;
pub mod hevc;
pub mod latm;
pub mod mpa;
pub mod mpeg2;
pub mod mpeg4;
pub mod opus;
pub mod video;

use cutlass_codec::{CodecId, StreamCodec, StreamParams, UnknownCodec};

use crate::psi::Kind;

/// One PES packet's payload and its header fields, timestamps already
/// unwrapped to the program clock.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Pes {
    pub payload: Vec<u8>,
    pub pts: Option<i64>,
    pub dts: Option<i64>,
    /// File offset of the transport packet that started this PES packet.
    pub position: u64,
}

/// One access unit, ready to become a [`cutlass_codec::Packet`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unit {
    pub bytes: Vec<u8>,
    pub pts: Option<i64>,
    pub dts: Option<i64>,
    /// Ticks of the 90 kHz clock, when the bitstream states a length.
    pub duration: Option<i64>,
    pub keyframe: bool,
    /// File offset of the transport packet that started the PES packet in
    /// which this unit starts.
    pub position: u64,
}

/// Why bytes were dropped while framing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameFault {
    /// An access unit grew past the packet cap and was dropped.
    Oversize { declared: u64, limit: u64 },
    /// More frames in one PES packet than [`MAX_UNITS_PER_PES`].
    TooManyUnits,
}

/// Access units a PES packet may split into. A real packet holds a few
/// dozen audio frames, or a few pictures, at most.
pub const MAX_UNITS_PER_PES: usize = 16_384;

/// What a stream's bitstream says about it, once enough of it was read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Facts {
    Video {
        codec: CodecId,
        width: u32,
        height: u32,
        extradata: Vec<u8>,
    },
    Audio {
        codec: StreamCodec,
        rate: u32,
        channels: u16,
        extradata: Vec<u8>,
    },
}

impl Facts {
    /// Stream parameters, falling back to an opaque stream when a size or
    /// rate is zero.
    #[must_use]
    pub fn params(&self) -> StreamParams {
        match self {
            Self::Video {
                codec,
                width,
                height,
                extradata,
            } => match cutlass_codec::FrameSize::try_new(*width, *height) {
                Ok(size) => {
                    StreamParams::video(StreamCodec::Known(*codec), size, extradata.clone())
                }
                Err(_) => StreamParams::opaque(StreamCodec::Known(*codec), extradata.clone()),
            },
            Self::Audio {
                codec,
                rate,
                channels,
                extradata,
            } => StreamParams::try_audio(codec.clone(), *rate, *channels, extradata.clone())
                .unwrap_or_else(|_| StreamParams::opaque(codec.clone(), extradata.clone())),
        }
    }
}

/// A codec this workspace does not name, by a tag such as `mpegts:mp2`.
#[must_use]
pub fn unknown(tag: &[u8]) -> StreamCodec {
    let tag = &tag[..tag.len().min(UnknownCodec::MAX_TAG)];
    // Within `MAX_TAG` the tag is always taken; the empty tag is the
    // fallback that cannot be refused either.
    UnknownCodec::new(tag.to_vec())
        .or_else(|_| UnknownCodec::new(Vec::new()))
        .map_or(StreamCodec::Known(CodecId::Pcm), StreamCodec::Unknown)
}

/// The framer of one elementary stream.
pub enum Framer {
    H264(video::VideoFramer<h264::H264>),
    Hevc(video::VideoFramer<hevc::Hevc>),
    Mpeg2(video::VideoFramer<mpeg2::Mpeg2>),
    Mpeg4(video::VideoFramer<mpeg4::Mpeg4>),
    Adts(audio::AudioFramer<adts::Adts>),
    Ac3(audio::AudioFramer<ac3::Ac3>),
    MpegAudio(audio::AudioFramer<mpa::MpegAudio>),
    Latm(audio::AudioFramer<latm::Loas>),
    Opus(opus::OpusFramer),
    /// One PES packet is one packet.
    Whole,
}

impl Framer {
    #[must_use]
    pub fn new(kind: Kind, opus_channels: Option<u8>, max_unit: usize) -> Self {
        match kind {
            Kind::H264 => Self::H264(video::VideoFramer::new(max_unit)),
            Kind::Hevc => Self::Hevc(video::VideoFramer::new(max_unit)),
            Kind::Mpeg2Video => Self::Mpeg2(video::VideoFramer::new(max_unit)),
            Kind::Adts => Self::Adts(audio::AudioFramer::new(adts::Adts::default())),
            Kind::Ac3 | Kind::Eac3 => Self::Ac3(audio::AudioFramer::new(ac3::Ac3::default())),
            Kind::MpegAudio => Self::MpegAudio(audio::AudioFramer::new(mpa::MpegAudio::default())),
            Kind::Latm => Self::Latm(audio::AudioFramer::new(latm::Loas::default())),
            Kind::Opus => Self::Opus(opus::OpusFramer::new(opus_channels)),
            Kind::Mpeg4Video => Self::Mpeg4(video::VideoFramer::new(max_unit)),
            Kind::Other => Self::Whole,
        }
    }

    /// Frames one PES packet. Finished units go to `out` in decode order.
    pub fn push(&mut self, pes: Pes, out: &mut Vec<Unit>) -> Result<(), FrameFault> {
        match self {
            Self::H264(framer) => framer.push(pes, out),
            Self::Hevc(framer) => framer.push(pes, out),
            Self::Mpeg2(framer) => framer.push(pes, out),
            Self::Mpeg4(framer) => framer.push(pes, out),
            Self::Adts(framer) => framer.push(pes, out),
            Self::Ac3(framer) => framer.push(pes, out),
            Self::MpegAudio(framer) => framer.push(pes, out),
            Self::Latm(framer) => framer.push(pes, out),
            Self::Opus(framer) => framer.push(pes, out),
            Self::Whole => {
                out.push(Unit {
                    bytes: pes.payload,
                    pts: pes.pts,
                    dts: pes.dts,
                    duration: None,
                    keyframe: true,
                    position: pes.position,
                });
                Ok(())
            }
        }
    }

    /// The stream ended: the unit still open is finished.
    pub fn flush(&mut self, out: &mut Vec<Unit>) {
        match self {
            Self::H264(framer) => framer.flush(out),
            Self::Hevc(framer) => framer.flush(out),
            Self::Mpeg2(framer) => framer.flush(out),
            Self::Mpeg4(framer) => framer.flush(out),
            Self::Adts(framer) => framer.flush(out),
            Self::Ac3(framer) => framer.flush(out),
            Self::MpegAudio(framer) => framer.flush(out),
            Self::Latm(framer) => framer.flush(out),
            Self::Opus(_) | Self::Whole => {}
        }
    }

    /// Forgets partial units, keeping what was learned about the stream.
    pub fn reset(&mut self) {
        match self {
            Self::H264(framer) => framer.reset(),
            Self::Hevc(framer) => framer.reset(),
            Self::Mpeg2(framer) => framer.reset(),
            Self::Mpeg4(framer) => framer.reset(),
            Self::Adts(framer) => framer.reset(),
            Self::Ac3(framer) => framer.reset(),
            Self::MpegAudio(framer) => framer.reset(),
            Self::Latm(framer) => framer.reset(),
            Self::Opus(_) | Self::Whole => {}
        }
    }

    /// Bytes held for a unit that is not finished yet.
    #[must_use]
    pub fn buffered(&self) -> usize {
        match self {
            Self::H264(framer) => framer.buffered(),
            Self::Hevc(framer) => framer.buffered(),
            Self::Mpeg2(framer) => framer.buffered(),
            Self::Mpeg4(framer) => framer.buffered(),
            Self::Adts(framer) => framer.buffered(),
            Self::Ac3(framer) => framer.buffered(),
            Self::MpegAudio(framer) => framer.buffered(),
            Self::Latm(framer) => framer.buffered(),
            Self::Opus(_) | Self::Whole => 0,
        }
    }

    /// The stream's parameters, once its bitstream gave them.
    #[must_use]
    pub fn facts(&self) -> Option<Facts> {
        match self {
            Self::H264(framer) => framer.facts(),
            Self::Hevc(framer) => framer.facts(),
            Self::Mpeg2(framer) => framer.facts(),
            Self::Mpeg4(framer) => framer.facts(),
            Self::Adts(framer) => framer.facts(),
            Self::Ac3(framer) => framer.facts(),
            Self::MpegAudio(framer) => framer.facts(),
            Self::Latm(framer) => framer.facts(),
            Self::Opus(framer) => framer.facts(),
            Self::Whole => None,
        }
    }

    /// Whether [`Self::facts`] gives any. Cheap enough to ask at every
    /// transport packet: a video stream's parameter sets, up to 1 MiB, are
    /// not copied for it.
    #[must_use]
    pub fn has_facts(&self) -> bool {
        match self {
            Self::H264(framer) => framer.has_facts(),
            Self::Hevc(framer) => framer.has_facts(),
            Self::Mpeg2(framer) => framer.has_facts(),
            Self::Mpeg4(framer) => framer.has_facts(),
            // Audio parameters are a few bytes.
            Self::Adts(_)
            | Self::Ac3(_)
            | Self::MpegAudio(_)
            | Self::Latm(_)
            | Self::Opus(_)
            | Self::Whole => self.facts().is_some(),
        }
    }

    /// Whether this stream's parameters come from its bitstream at all.
    #[must_use]
    pub const fn learns_facts(&self) -> bool {
        !matches!(self, Self::Whole)
    }
}

/// Tells whether the first picture of a video PES payload is a keyframe, by
/// the rules its framer uses, from as few of its bytes as say so. The bytes
/// come a transport packet at a time and each is searched once.
#[derive(Default)]
pub struct HeadScan {
    data: Vec<u8>,
    /// Start-code position of the unit not decided on yet.
    unit: Option<usize>,
    /// The start-code search resumes here.
    searched: usize,
    /// A unit before the first picture marked it as a keyframe.
    key: bool,
}

impl HeadScan {
    /// Bytes taken so far.
    #[must_use]
    pub const fn taken(&self) -> usize {
        self.data.len()
    }

    /// Takes the next bytes of the payload. `None` while they end before
    /// the first picture's header, or when `kind` is not video.
    pub fn push(&mut self, kind: Kind, more: &[u8]) -> Option<bool> {
        self.data.extend_from_slice(more);
        match kind {
            Kind::H264 => self.scan::<h264::H264>(),
            Kind::Hevc => self.scan::<hevc::Hevc>(),
            Kind::Mpeg2Video => self.scan::<mpeg2::Mpeg2>(),
            Kind::Mpeg4Video => self.scan::<mpeg4::Mpeg4>(),
            _ => None,
        }
    }

    fn scan<S: video::Syntax>(&mut self) -> Option<bool> {
        // Whether a unit is a keyframe does not depend on the units before
        // it, so no syntax state is kept between calls.
        let mut syntax = S::default();
        loop {
            let next = bits::find_start_code(&self.data, self.searched);
            // The last two bytes may begin a start code.
            let resume = self.data.len().saturating_sub(2).max(self.searched);
            self.searched = next.unwrap_or(resume);
            if let Some(at) = self.unit {
                let body = at + 3;
                let end = next.unwrap_or(self.data.len());
                let complete = next.is_some() && end <= body + S::HEAD;
                let head = self.data.get(body..end.min(body + S::HEAD))?;
                match syntax.classify(head, complete) {
                    video::Class::NeedMore => return None,
                    video::Class::Opens { key, .. } => self.key |= key,
                    video::Class::Picture { key, .. } => return Some(key || self.key),
                    video::Class::Inside { .. } => {}
                }
            }
            self.unit = Some(next?);
            self.searched = next? + 3;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Framer, HeadScan, Pes};
    use crate::psi::Kind;

    #[test]
    fn a_framer_has_facts_exactly_when_it_gives_them() {
        let h264_sps: &[u8] = &[
            0, 0, 1, 0x67, 0x64, 0x00, 0x28, 0xAC, 0xD9, 0x40, 0x78, 0x02, 0x27, 0xE5, 0xC0, 0x44,
            0x00, 0x00, 0x03, 0x00, 0x04, 0x00, 0x00, 0x03, 0x00, 0xC8, 0x3C, 0x60, 0xC6, 0x58,
        ];
        let hevc_sps: &[u8] = &[
            0, 0, 1, 0x42, 0x01, 0x01, 0x01, 0x60, 0x00, 0x00, 0x03, 0x00, 0x90, 0x00, 0x00, 0x03,
            0x00, 0x00, 0x03, 0x00, 0x78, 0xA0, 0x03, 0xC0, 0x80, 0x10, 0xE5, 0x96, 0x56, 0x69,
            0x24, 0xCA, 0xF0, 0x16, 0x80, 0x80, 0x00, 0x00, 0x03, 0x00, 0x80, 0x00, 0x00, 0x0C,
            0x84,
        ];
        let mpeg2_sequence: &[u8] = &[
            0, 0, 1, 0xB3, 0x2D, 0x02, 0x40, 0x33, 0xFF, 0xFF, 0xE0, 0x18,
        ];
        let mpeg4_layer: &[u8] = &[
            0, 0, 1, 0x20, 0x00, 0xC4, 0x8D, 0x88, 0x00, 0xCD, 0x03, 0x04, 0x08, 0x14, 0x43,
        ];
        for (kind, unit) in [
            (Kind::H264, h264_sps),
            (Kind::Hevc, hevc_sps),
            (Kind::Mpeg2Video, mpeg2_sequence),
            (Kind::Mpeg4Video, mpeg4_layer),
        ] {
            let mut framer = Framer::new(kind, None, 1 << 20);
            assert!(!framer.has_facts() && framer.facts().is_none(), "{kind:?}");
            let mut payload = unit.to_vec();
            // The next start code ends the unit.
            payload.extend_from_slice(&[0, 0, 1, 0x0C, 0, 0, 1, 0x0C, 0]);
            let pes = Pes {
                payload,
                ..Pes::default()
            };
            framer.push(pes, &mut Vec::new()).expect("push");
            assert!(framer.has_facts() && framer.facts().is_some(), "{kind:?}");
        }
    }

    #[test]
    fn a_head_read_in_pieces_of_any_size_says_what_the_whole_does() {
        // A delimiter, a filler unit, then an IDR slice or a plain one.
        for (slice, key) in [(0x65, true), (0x41, false)] {
            let mut head = vec![0, 0, 0, 1, 0x09, 0xF0, 0, 0, 1, 0x0C];
            head.extend_from_slice(&[0xFF; 300]);
            head.extend_from_slice(&[0, 0, 0, 1, slice, 0x88]);
            head.extend_from_slice(&[0x55; 70]);
            for piece in 1..head.len() {
                let mut scan = HeadScan::default();
                let found = head
                    .chunks(piece)
                    .find_map(|bytes| scan.push(Kind::H264, bytes));
                assert_eq!(found, Some(key), "pieces of {piece}");
            }
        }
    }
}
