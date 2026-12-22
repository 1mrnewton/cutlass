//! Maps this parser's tracks and samples onto the shared demux contract.
//!
//! The box parser keeps its own packet and stream types. This module is the
//! boundary `engine` can hold as `Box<dyn Demux>`.

use crate::legacy::{
    CodecId as LegacyCodec, Edit as LegacyEdit, Error, MediaKind, Packet as LegacyPacket, Source,
    Stream as LegacyStream,
};
use cutlass_codec::{
    CodecId, FrameSize, Packet, PacketError, StreamCodec, StreamParams, Timescale, Timestamp,
    UnknownCodec,
};
use cutlass_container::{
    Edit, Input, Language, OpenError, ReadError, SeekError, Stream, TrackId, Trim,
};
use std::io::{Read, Seek};

pub(crate) struct RandomSource<R> {
    input: Input<R>,
    length: u64,
    /// A read failed, so the reader may not be where `input` says it is.
    lost: bool,
}

impl<R> RandomSource<R> {
    pub(crate) fn new(input: Input<R>, length: u64) -> Self {
        Self {
            input,
            length,
            lost: false,
        }
    }
}

impl<R: Read> RandomSource<R> {
    pub(crate) fn consumed(&self) -> u64 {
        self.input.consumed()
    }
}

impl<R: Read + Seek> Source for RandomSource<R> {
    fn len(&self) -> u64 {
        self.length
    }

    fn read_exact_at(&mut self, at: u64, buf: &mut [u8]) -> Result<(), Error> {
        // Samples of one chunk follow each other, so most reads start
        // where the last one ended and need no seek.
        if self.lost || self.input.position() != at {
            self.input.seek(at).map_err(source_error)?;
            self.lost = false;
        }
        if let Err(error) = self.input.read_exact(buf) {
            self.lost = true;
            return Err(source_error(error));
        }
        Ok(())
    }
}

pub(crate) fn map_open(error: Error) -> OpenError {
    match error {
        Error::NotThisFamily => OpenError::Unrecognized {
            family: cutlass_codec::ContainerId::Isobmff,
        },
        Error::UnsupportedBrand { .. } => OpenError::UnsupportedBrand {
            family: cutlass_codec::ContainerId::Isobmff,
        },
        Error::DuplicateTrack { id } => OpenError::DuplicateTrack { id },
        other => OpenError::Source {
            message: other.to_string(),
        },
    }
}

pub(crate) fn map_read(error: Error) -> ReadError {
    match error {
        Error::Missing { what: "track" } => ReadError::Seek(SeekError::UnknownTrack),
        Error::SeekLimited {
            reason: "track has no sample index",
        } => ReadError::Seek(SeekError::NoIndex),
        Error::SeekLimited {
            reason: "track has no sync samples",
        } => ReadError::Seek(SeekError::NoIndex),
        other => ReadError::Source {
            message: other.to_string(),
        },
    }
}

pub(crate) fn map_streams(
    movie_timescale: u32,
    streams: &[LegacyStream],
) -> Result<Vec<Stream>, OpenError> {
    let mut shared = Vec::with_capacity(streams.len());
    for stream in streams {
        shared.push(map_stream(movie_timescale, stream)?);
    }
    Ok(shared)
}

pub(crate) fn to_shared(packet: LegacyPacket) -> Result<Packet, ReadError> {
    let timestamp = Timestamp::try_new(
        Some(packet.dts),
        Some(packet.pts),
        Some(i64::from(packet.duration)),
    )
    .map_err(packet_error)?;
    let timescale = Timescale::new(packet.timescale.get());
    Packet::try_new(
        packet.track_id,
        packet.payload,
        timestamp,
        timescale,
        packet.keyframe,
    )
    .map_err(packet_error)
}

fn map_stream(movie_timescale: u32, stream: &LegacyStream) -> Result<Stream, OpenError> {
    let params = &stream.params;
    let timescale = Timescale::new(params.timescale.get());
    if !timescale.is_clock() {
        return Err(OpenError::Source {
            message: "track timescale is zero".to_owned(),
        });
    }
    let codec = map_codec(params.codec)?;
    // Opus decoders and the Ogg mux read an `OpusHead`; `dOps` holds the
    // same fields big-endian. The pre-skip is the encoder delay.
    let mut extradata = params.extradata.clone();
    let mut trim = Trim::default();
    if params.codec == LegacyCodec::Opus
        && let Some(head) = crate::opus::head(&params.extradata)
    {
        trim = Trim::new(crate::opus::pre_skip(&head).map(u64::from), None);
        extradata = head;
    }
    // PCM has no configuration box: its layout is the entry's sample format,
    // handed to the decoder as the three layout bytes `cutlass-pcm` reads.
    if params.codec == LegacyCodec::Pcm
        && let MediaKind::Audio(audio) = params.kind
        && let Some(layout) = pcm_layout(audio.format)
    {
        extradata = layout.to_vec();
    }
    let described = match params.kind {
        MediaKind::Video(video) => {
            let size =
                FrameSize::try_new(video.width, video.height).map_err(|_| OpenError::Source {
                    message: "frame size is empty".to_owned(),
                })?;
            StreamParams::video(codec, size, extradata)
        }
        MediaKind::Audio(audio) => {
            StreamParams::try_audio(codec, audio.sample_rate, audio.channels, extradata).map_err(
                |error| OpenError::Source {
                    message: error.to_string(),
                },
            )?
        }
        MediaKind::Data => StreamParams::opaque(codec, extradata),
    };
    let mut edits = Vec::with_capacity(stream.edits.len());
    for edit in &stream.edits {
        edits.push(map_edit(edit, movie_timescale, params.timescale.get())?);
    }
    // An `iTunSMPB` note stands in for the edit list the file does not
    // have: one edit over the valid samples, as the CAF and Ogg demuxers
    // state their priming, and the same counts as the trim.
    if let Some(note) = stream.gapless
        && let MediaKind::Audio(audio) = params.kind
        && let Some(edit) = gapless_edit(note)
    {
        edits.push(edit);
        let rate = audio.sample_rate;
        let ticks = params.timescale.get();
        trim = Trim::new(
            samples_of(note.priming, rate, ticks),
            samples_of(note.remainder, rate, ticks),
        );
    }
    Ok(Stream::new(
        TrackId::new(params.track_id),
        described,
        timescale,
        language(params.language),
        edits,
        trim,
    )
    .with_display(stream.display))
}

/// The edit an `iTunSMPB` note describes: play the valid ticks from the
/// end of the priming, at the file's rate.
fn gapless_edit(note: crate::legacy::Gapless) -> Option<Edit> {
    let start = i64::try_from(note.priming).ok()?;
    let valid = i64::try_from(note.valid).ok()?;
    Edit::try_new(Some(start), valid, 65_536, 65_536).ok()
}

/// `ticks` of a `timescale` clock in samples at `rate`, when that is a whole
/// number: an HE-AAC track often counts its ticks at half its output rate.
fn samples_of(ticks: u64, rate: u32, timescale: u32) -> Option<u64> {
    let scaled = u128::from(ticks) * u128::from(rate);
    let per = u128::from(timescale.max(1));
    if !scaled.is_multiple_of(per) {
        return None;
    }
    u64::try_from(scaled / per).ok()
}

fn map_edit(
    edit: &LegacyEdit,
    movie_timescale: u32,
    media_timescale: u32,
) -> Result<Edit, OpenError> {
    let duration = scale_duration(edit.segment_duration, movie_timescale, media_timescale)?;
    Edit::try_new(edit.media_time, duration, edit.media_rate, 65_536).map_err(|error| {
        OpenError::Source {
            message: error.to_string(),
        }
    })
}

fn scale_duration(value: u64, from: u32, to: u32) -> Result<i64, OpenError> {
    if from == 0 || to == 0 {
        return Err(OpenError::Source {
            message: "edit timescale is zero".to_owned(),
        });
    }
    let scaled = u128::from(value) * u128::from(to) / u128::from(from);
    i64::try_from(scaled).map_err(|_| OpenError::Source {
        message: "edit duration does not fit".to_owned(),
    })
}

fn language(bytes: [u8; 3]) -> Option<Language> {
    let text = std::str::from_utf8(&bytes).ok()?;
    Language::new(text).ok()
}

fn map_codec(codec: LegacyCodec) -> Result<StreamCodec, OpenError> {
    let known = match codec {
        LegacyCodec::H264 => CodecId::H264,
        LegacyCodec::Hevc => CodecId::Hevc,
        LegacyCodec::Av1 => CodecId::Av1,
        LegacyCodec::Vp8 => CodecId::Vp8,
        LegacyCodec::Vp9 => CodecId::Vp9,
        LegacyCodec::Mpeg4 => CodecId::Mpeg4,
        LegacyCodec::Mpeg2 => CodecId::Mpeg2,
        LegacyCodec::Mjpeg => CodecId::Mjpeg,
        LegacyCodec::ProRes => CodecId::Prores,
        LegacyCodec::Aac => CodecId::Aac,
        LegacyCodec::Opus => CodecId::Opus,
        LegacyCodec::Mp3 => CodecId::Mp3,
        LegacyCodec::Flac => CodecId::Flac,
        LegacyCodec::Pcm => CodecId::Pcm,
        LegacyCodec::Vorbis => CodecId::Vorbis,
        LegacyCodec::Alac => CodecId::Alac,
        LegacyCodec::Ac3 => CodecId::Ac3,
        LegacyCodec::Eac3 => CodecId::Eac3,
        LegacyCodec::Jpeg => CodecId::Jpeg,
        LegacyCodec::Png => CodecId::Png,
        LegacyCodec::Webp => CodecId::Webp,
        LegacyCodec::Gif => CodecId::Gif,
        LegacyCodec::Unknown(tag) => {
            let unknown = UnknownCodec::new(tag.to_vec()).map_err(|error| OpenError::Source {
                message: error.to_string(),
            })?;
            return Ok(StreamCodec::Unknown(unknown));
        }
    };
    Ok(StreamCodec::Known(known))
}

fn source_error(error: cutlass_container::SourceError) -> Error {
    Error::Source {
        message: error.to_string(),
    }
}

fn packet_error(error: PacketError) -> ReadError {
    ReadError::Source {
        message: error.to_string(),
    }
}

/// The `cutlass-pcm` layout bytes (coding, byte order, interleaved) for an
/// entry's sample format, or `None` when the entry did not say.
pub(crate) const fn pcm_layout(format: crate::legacy::SampleFormat) -> Option<[u8; 3]> {
    use crate::legacy::SampleFormat as F;
    Some(match format {
        F::U8 => [11, 0, 0],
        F::S8 => [6, 0, 0],
        F::S16Le => [1, 0, 0],
        F::S16Be => [1, 1, 0],
        F::S24Le => [2, 0, 0],
        F::S24Be => [2, 1, 0],
        F::S32Le => [3, 0, 0],
        F::S32Be => [3, 1, 0],
        F::F32Le => [4, 0, 0],
        F::F32Be => [4, 1, 0],
        F::F64Le => [5, 0, 0],
        F::F64Be => [5, 1, 0],
        F::Unknown => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::RandomSource;
    use crate::legacy::Source;
    use cutlass_container::{Input, Limits};
    use std::io::{Cursor, Read, Seek, SeekFrom};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// Counts seeks, and fails the read that crosses `fail_at` once.
    struct Counting {
        inner: Cursor<Vec<u8>>,
        seeks: Arc<AtomicU32>,
        fail_at: Option<u64>,
    }

    impl Read for Counting {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if let Some(at) = self.fail_at
                && self.inner.position() >= at
            {
                self.fail_at = None;
                // The reader moved before it failed.
                self.inner.set_position(self.inner.position() + 1);
                return Err(std::io::Error::other("lost"));
            }
            self.inner.read(buf)
        }
    }

    impl Seek for Counting {
        fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
            self.seeks.fetch_add(1, Ordering::Relaxed);
            self.inner.seek(pos)
        }
    }

    fn source(fail_at: Option<u64>) -> (RandomSource<Counting>, Arc<AtomicU32>, Vec<u8>) {
        let data: Vec<u8> = (0..=255).collect();
        let seeks = Arc::new(AtomicU32::new(0));
        let reader = Counting {
            inner: Cursor::new(data.clone()),
            seeks: Arc::clone(&seeks),
            fail_at,
        };
        let length = u64::try_from(data.len()).unwrap();
        let input = Input::random(reader, length, Limits::standard());
        (RandomSource::new(input, length), seeks, data)
    }

    #[test]
    fn a_read_that_follows_the_last_one_does_not_seek() {
        let (mut source, seeks, data) = source(None);
        let mut buf = [0u8; 16];
        source.read_exact_at(32, &mut buf).unwrap();
        assert_eq!(buf, data[32..48]);
        assert_eq!(seeks.load(Ordering::Relaxed), 1);
        // The next samples of the chunk start where that read ended.
        source.read_exact_at(48, &mut buf).unwrap();
        source.read_exact_at(64, &mut buf).unwrap();
        assert_eq!(buf, data[64..80]);
        assert_eq!(seeks.load(Ordering::Relaxed), 1);
        // Anywhere else seeks, backwards included.
        source.read_exact_at(8, &mut buf).unwrap();
        assert_eq!(buf, data[8..24]);
        assert_eq!(seeks.load(Ordering::Relaxed), 2);
        // A read at the first byte of a fresh source needs none.
        let (mut fresh, seeks, data) = self::source(None);
        fresh.read_exact_at(0, &mut buf).unwrap();
        assert_eq!(buf, data[..16]);
        assert_eq!(seeks.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_failed_read_makes_the_next_read_seek() {
        let (mut source, seeks, data) = source(Some(16));
        let mut buf = [0u8; 16];
        source.read_exact_at(0, &mut buf).unwrap();
        assert!(source.read_exact_at(16, &mut buf).is_err());
        let before = seeks.load(Ordering::Relaxed);
        // The reader is no longer at 16, whatever the count of bytes says.
        source.read_exact_at(16, &mut buf).unwrap();
        assert_eq!(buf, data[16..32]);
        assert_eq!(seeks.load(Ordering::Relaxed), before + 1);
        // Past the end is refused and the source still reads.
        assert!(source.read_exact_at(250, &mut buf).is_err());
        source.read_exact_at(100, &mut buf).unwrap();
        assert_eq!(buf, data[100..116]);
    }
}
