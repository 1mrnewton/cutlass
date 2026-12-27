//! LOAS `AudioSyncStream` around one LATM program and one layer.
//!
//! The multiplex follows ISO/IEC 14496-3 subclause 1.7 and the subset
//! ffmpeg writes: `audioMuxVersion` 0, one subframe, `frameLengthType` 0,
//! no other-data, and no LATM CRC. A second program or layer is rejected.
//! The first frame carries `StreamMuxConfig`. Later frames may reuse it.
//! `AudioSpecificConfig` has to already be in [`CodecParams::extra`]; this
//! crate does not invent one.

use std::collections::VecDeque;

use crate::Pending;
use crate::api::{Demuxer, Muxer, StreamInfo};
use cutlass_codec::access::{CodecError, CodecParams, Packet};
use cutlass_codec::{CodecId, ContainerId};

const MAX_FRAME: usize = 0x1FFF;
const MAX_BUFFER: usize = 1 << 20;
const MAX_RESYNC: usize = 1 << 20;

pub struct LatmDemuxer {
    pending: Pending,
    ready: VecDeque<Packet>,
    streams: Vec<StreamInfo>,
    asc: Option<ParsedAsc>,
    ended: bool,
    skipped: usize,
    samples: u64,
}

pub struct LatmMuxer {
    params: Option<CodecParams>,
    bytes: Vec<u8>,
    sent_config: bool,
    /// The configuration's own bits, without its byte padding.
    config_bits: usize,
    done: bool,
    samples: u64,
}

impl LatmDemuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pending: Pending::default(),
            ready: VecDeque::new(),
            streams: Vec::new(),
            asc: None,
            ended: false,
            skipped: 0,
            samples: 0,
        }
    }

    pub fn push_bytes(&mut self, data: &[u8]) -> Result<(), CodecError> {
        if self.ended {
            return Err(CodecError::InvalidApi {
                what: "push after finish",
            });
        }
        self.pending.push(data, MAX_BUFFER)?;
        self.pull()
    }

    pub fn finish_bytes(&mut self) -> Result<(), CodecError> {
        self.ended = true;
        self.pull()?;
        if self.pending.bytes().is_empty() {
            Ok(())
        } else {
            Err(CodecError::Truncated {
                at_bit: 0,
                what: "loas frame",
            })
        }
    }

    fn pull(&mut self) -> Result<(), CodecError> {
        loop {
            let bytes = self.pending.bytes();
            if bytes.len() < 3 {
                return Ok(());
            }
            let length = (usize::from(bytes[1] & 0x1F) << 8) | usize::from(bytes[2]);
            if bytes[0] != 0x56 || bytes[1] & 0xE0 != 0xE0 || length == 0 {
                let left = (MAX_RESYNC + 1).saturating_sub(self.skipped);
                self.skipped += self.pending.resync(0x56, 2, left);
                if self.skipped > MAX_RESYNC {
                    return Err(CodecError::Limit { what: "resync" });
                }
                continue;
            }
            let Some(element) = bytes.get(3..3 + length).map(<[u8]>::to_vec) else {
                return Ok(());
            };
            self.pending.take(3 + length);
            self.skipped = 0;
            self.take_element(&element)?;
        }
    }

    fn take_element(&mut self, element: &[u8]) -> Result<(), CodecError> {
        let mut bits = Bits::new(element);
        let same = bits.read(1)? == 1;
        if !same {
            let asc = match read_mux_config(&mut bits) {
                Ok(asc) => asc,
                Err(error) => {
                    // A configuration this crate does not read is still the
                    // one later frames reuse. A damaged one is not.
                    if matches!(error, CodecError::Unsupported { .. }) {
                        self.asc = None;
                    }
                    return Err(error);
                }
            };
            match self.streams.first() {
                Some(stream) if stream.params.extra != asc.bytes => {
                    // Frames that reuse it are not in the stream's layout.
                    self.asc = None;
                    return Err(CodecError::Unsupported {
                        what: "configuration change",
                    });
                }
                Some(_) => {}
                None => {
                    let mut params = CodecParams::audio(CodecId::Aac, asc.rate, asc.layout.clone());
                    params.extra.clone_from(&asc.bytes);
                    self.streams.push(StreamInfo {
                        index: 0,
                        timescale: asc.rate,
                        params,
                    });
                }
            }
            self.asc = Some(asc);
        } else if self.asc.is_none() {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "stream mux config",
            });
        }
        let Some(asc) = self.asc.as_ref() else {
            return Err(CodecError::Malformed {
                at_bit: 0,
                what: "stream mux config",
            });
        };
        let frame = i64::from(asc.frame);
        let rate = asc.rate;
        let advance = u64::from(asc.frame);
        let size = payload_length(&mut bits)?;
        let payload = bits.read_bytes(size)?;
        let pts = i64::try_from(self.samples).unwrap_or(i64::MAX);
        self.samples = self.samples.saturating_add(advance);
        self.ready
            .push_back(Packet::audio(payload, pts, frame, rate));
        Ok(())
    }
}

impl Default for LatmDemuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Demuxer for LatmDemuxer {
    fn id(&self) -> ContainerId {
        ContainerId::Latm
    }

    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }

    fn next_packet(&mut self) -> Result<Option<Packet>, CodecError> {
        if let Some(packet) = self.ready.pop_front() {
            return Ok(Some(packet));
        }
        self.pull()?;
        if let Some(packet) = self.ready.pop_front() {
            return Ok(Some(packet));
        }
        if self.ended {
            if self.pending.bytes().is_empty() {
                Ok(None)
            } else {
                Err(CodecError::Truncated {
                    at_bit: 0,
                    what: "loas frame",
                })
            }
        } else {
            Err(CodecError::NeedMoreData)
        }
    }
}

impl LatmMuxer {
    #[must_use]
    pub fn new() -> Self {
        Self {
            params: None,
            bytes: Vec::new(),
            sent_config: false,
            config_bits: 0,
            done: false,
            samples: 0,
        }
    }
}

impl Default for LatmMuxer {
    fn default() -> Self {
        Self::new()
    }
}

impl Muxer for LatmMuxer {
    fn id(&self) -> ContainerId {
        ContainerId::Latm
    }

    fn add_stream(&mut self, params: CodecParams) -> Result<u32, CodecError> {
        if self.params.is_some() {
            return Err(CodecError::Unsupported { what: "streams" });
        }
        if params.codec != CodecId::Aac {
            return Err(CodecError::Unsupported {
                what: "audio object type",
            });
        }
        if params.extra.is_empty() || params.extra.len() > 64 {
            return Err(CodecError::InvalidApi {
                what: "audio specific config",
            });
        }
        self.config_bits = asc_bits(&params.extra)?;
        self.params = Some(params);
        Ok(0)
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<(), CodecError> {
        if self.done {
            return Err(CodecError::InvalidApi {
                what: "write after finish",
            });
        }
        let Some(params) = &self.params else {
            return Err(CodecError::InvalidApi { what: "stream" });
        };
        if packet.data.is_empty() || packet.data.len() > MAX_FRAME {
            return Err(CodecError::Limit { what: "loas frame" });
        }
        let mut body = BitOut::new();
        if self.sent_config {
            body.write(1, 1);
        } else {
            body.write(0, 1);
            write_mux_config(&mut body, &params.extra, self.config_bits);
            self.sent_config = true;
        }
        write_length(&mut body, packet.data.len());
        for byte in &packet.data {
            body.write(u32::from(*byte), 8);
        }
        let element = body.finish();
        if element.len() > MAX_FRAME {
            return Err(CodecError::Limit { what: "loas frame" });
        }
        let mut header = [0x56, 0xE0, 0x00];
        header[1] |= u8::try_from((element.len() >> 8) & 0x1F).unwrap_or(0);
        header[2] |= u8::try_from(element.len() & 0xFF).unwrap_or(0);
        self.bytes.extend_from_slice(&header);
        self.bytes.extend_from_slice(&element);
        self.samples = self.samples.saturating_add(1024);
        Ok(())
    }

    fn finish(&mut self) -> Result<Vec<u8>, CodecError> {
        if self.done {
            return Err(CodecError::InvalidApi {
                what: "second finish",
            });
        }
        self.done = true;
        Ok(self.bytes.clone())
    }
}

/// How many bits of a padded `AudioSpecificConfig` are its own: LATM
/// carries it unpadded, so a 25-bit explicit SBR configuration must not
/// bring its seven padding bits.
fn asc_bits(asc: &[u8]) -> Result<usize, CodecError> {
    let mut bits = Bits::new(asc);
    let _ = read_asc(&mut bits)?;
    Ok(bits.pos)
}

fn write_mux_config(out: &mut BitOut, asc: &[u8], count: usize) {
    out.write(0, 1);
    out.write(1, 1);
    out.write(0, 6);
    out.write(0, 4);
    out.write(0, 3);
    for at in 0..count {
        let bit = asc.get(at / 8).map_or(0, |byte| (byte >> (7 - at % 8)) & 1);
        out.write(u32::from(bit), 1);
    }
    out.write(0, 3);
    out.write(0xFF, 8);
    out.write(0, 1);
    out.write(0, 1);
}

fn write_length(out: &mut BitOut, mut size: usize) {
    while size >= 255 {
        out.write(255, 8);
        size -= 255;
    }
    let tail = u32::try_from(size).unwrap_or(0);
    out.write(tail, 8);
}

struct ParsedAsc {
    bytes: Vec<u8>,
    rate: u32,
    layout: cutlass_codec::access::ChannelLayout,
    frame: u32,
}

fn read_mux_config(bits: &mut Bits<'_>) -> Result<ParsedAsc, CodecError> {
    if bits.read(1)? != 0 {
        return Err(CodecError::Unsupported {
            what: "audio mux version",
        });
    }
    if bits.read(1)? != 1 {
        return Err(CodecError::Unsupported {
            what: "time framing",
        });
    }
    if bits.read(6)? != 0 {
        return Err(CodecError::Unsupported { what: "subframes" });
    }
    if bits.read(4)? != 0 || bits.read(3)? != 0 {
        return Err(CodecError::Unsupported { what: "programs" });
    }
    let asc = read_asc(bits)?;
    if bits.read(3)? != 0 {
        return Err(CodecError::Unsupported {
            what: "frame length type",
        });
    }
    let _fullness = bits.read(8)?;
    if bits.read(1)? != 0 {
        return Err(CodecError::Unsupported { what: "other data" });
    }
    if bits.read(1)? != 0 {
        return Err(CodecError::Unsupported { what: "latm crc" });
    }
    Ok(asc)
}

fn read_asc(bits: &mut Bits<'_>) -> Result<ParsedAsc, CodecError> {
    let start = bits.pos;
    let aot = read_aot(bits)?;
    let mut rate = read_rate(bits)?;
    let channels = bits.read(4)?;
    // Explicit SBR (object type 5, or 29 with parametric stereo) decodes
    // at the extension rate, two output samples per core sample.
    let mut upsample = 1;
    if aot == 5 || aot == 29 {
        rate = read_rate(bits)?;
        upsample = 2;
        let core = read_aot(bits)?;
        if core != 2 {
            return Err(CodecError::Unsupported {
                what: "audio object type",
            });
        }
    } else if aot != 2 {
        return Err(CodecError::Unsupported {
            what: "audio object type",
        });
    }
    let layout = layout_for(channels)?;
    let frame = if bits.read(1)? == 0 { 1024 } else { 960 } * upsample;
    if bits.read(1)? != 0 {
        return Err(CodecError::Unsupported { what: "core coder" });
    }
    if bits.read(1)? != 0 {
        return Err(CodecError::Unsupported { what: "extension" });
    }
    Ok(ParsedAsc {
        bytes: bits.bytes_from(start)?,
        rate,
        layout,
        frame,
    })
}

fn layout_for(config: u32) -> Result<cutlass_codec::access::ChannelLayout, CodecError> {
    use cutlass_codec::access::{Channel, ChannelLayout};
    let channels = match config {
        1 => return Ok(ChannelLayout::mono()),
        2 => return Ok(ChannelLayout::stereo()),
        3 => vec![
            Channel::FrontCenter,
            Channel::FrontLeft,
            Channel::FrontRight,
        ],
        4 => vec![
            Channel::FrontCenter,
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::BackCenter,
        ],
        5 => vec![
            Channel::FrontCenter,
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::BackLeft,
            Channel::BackRight,
        ],
        6 => return Ok(ChannelLayout::five_one()),
        7 => return Ok(ChannelLayout::seven_one_wide()),
        11 => vec![
            Channel::FrontCenter,
            Channel::FrontLeft,
            Channel::FrontRight,
            Channel::BackLeft,
            Channel::BackRight,
            Channel::BackCenter,
            Channel::Lfe,
        ],
        12 => return Ok(ChannelLayout::seven_one()),
        _ => {
            return Err(CodecError::Unsupported {
                what: "channel configuration",
            });
        }
    };
    ChannelLayout::new(channels).map_err(|_| CodecError::Unsupported {
        what: "channel configuration",
    })
}

fn read_aot(bits: &mut Bits<'_>) -> Result<u32, CodecError> {
    let aot = bits.read(5)?;
    if aot == 31 {
        Ok(32 + bits.read(6)?)
    } else {
        Ok(aot)
    }
}

fn read_rate(bits: &mut Bits<'_>) -> Result<u32, CodecError> {
    const RATES: [u32; 13] = [
        96_000, 88_200, 64_000, 48_000, 44_100, 32_000, 24_000, 22_050, 16_000, 12_000, 11_025,
        8_000, 7_350,
    ];
    let index = bits.read(4)?;
    if index == 0xF {
        return bits.read(24);
    }
    RATES
        .get(index as usize)
        .copied()
        .ok_or(CodecError::Malformed {
            at_bit: bits.pos as u64,
            what: "sample rate",
        })
}

fn payload_length(bits: &mut Bits<'_>) -> Result<usize, CodecError> {
    let mut total = 0usize;
    loop {
        let chunk = usize::try_from(bits.read(8)?).unwrap_or(0);
        total = total.saturating_add(chunk);
        if total > MAX_FRAME {
            return Err(CodecError::Limit { what: "loas frame" });
        }
        if chunk != 255 {
            return Ok(total);
        }
    }
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read(&mut self, n: u32) -> Result<u32, CodecError> {
        if n > 24 || self.left() < n as usize {
            return Err(CodecError::Truncated {
                at_bit: self.pos as u64,
                what: "latm",
            });
        }
        let mut value = 0u32;
        for _ in 0..n {
            let byte = self.data[self.pos / 8];
            let shift = 7 - (self.pos % 8);
            value = (value << 1) | u32::from((byte >> shift) & 1);
            self.pos += 1;
        }
        Ok(value)
    }

    fn read_bytes(&mut self, count: usize) -> Result<Vec<u8>, CodecError> {
        let mut out = Vec::with_capacity(count);
        for _ in 0..count {
            out.push(u8::try_from(self.read(8)?).unwrap_or(0));
        }
        Ok(out)
    }

    fn bytes_from(&self, start: usize) -> Result<Vec<u8>, CodecError> {
        if self.pos < start {
            return Err(CodecError::Malformed {
                at_bit: self.pos as u64,
                what: "audio specific config",
            });
        }
        // A configuration that is not a whole number of bytes, such as
        // explicit SBR's 25 bits, is zero-padded as in an `esds`.
        let mut out = Vec::new();
        let mut at = start;
        while at < self.pos {
            let mut byte = 0u8;
            for shift in (0..8).rev() {
                if at < self.pos {
                    let src = self.data[at / 8];
                    let bit = (src >> (7 - (at % 8))) & 1;
                    byte |= bit << shift;
                }
                at += 1;
            }
            out.push(byte);
        }
        Ok(out)
    }

    fn left(&self) -> usize {
        self.data.len().saturating_mul(8).saturating_sub(self.pos)
    }
}

struct BitOut {
    data: Vec<u8>,
    acc: u8,
    bits: u8,
}

impl BitOut {
    fn new() -> Self {
        Self {
            data: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    fn write(&mut self, value: u32, n: u32) {
        for shift in (0..n).rev() {
            let bit = ((value >> shift) & 1) as u8;
            self.acc = (self.acc << 1) | bit;
            self.bits += 1;
            if self.bits == 8 {
                self.data.push(self.acc);
                self.acc = 0;
                self.bits = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.acc <<= 8 - self.bits;
            self.data.push(self.acc);
        }
        self.data
    }
}

#[cfg(test)]
mod tests {
    use super::{LatmDemuxer, LatmMuxer};
    use crate::{Demuxer, Muxer};
    use cutlass_codec::CodecId;
    use cutlass_codec::access::{ChannelLayout, CodecError, CodecParams, Packet};

    fn params() -> CodecParams {
        let mut params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        params.extra = vec![0x11, 0x88];
        params
    }

    /// One LOAS frame holding `payload`, with its configuration or without.
    fn loas(config: Option<&[u8]>, payload: &[u8]) -> Vec<u8> {
        let mut body = super::BitOut::new();
        body.write(u32::from(config.is_none()), 1);
        if let Some(asc) = config {
            super::write_mux_config(&mut body, asc, super::asc_bits(asc).unwrap());
        }
        super::write_length(&mut body, payload.len());
        for byte in payload {
            body.write(u32::from(*byte), 8);
        }
        let element = body.finish();
        let mut frame = vec![0x56, 0xE0, u8::try_from(element.len()).unwrap()];
        frame.extend(element);
        frame
    }

    #[test]
    fn frames_after_a_refused_configuration_wait_for_the_first_one_again() {
        let stereo = [0x12, 0x10];
        let surround = [0x11, 0xB0];
        let mut demux = LatmDemuxer::new();
        demux.push_bytes(&loas(Some(&stereo), b"AAAA")).unwrap();
        demux.push_bytes(&loas(None, b"BBBB")).unwrap();
        assert_eq!(
            demux.push_bytes(&loas(Some(&surround), b"CCCC")),
            Err(CodecError::Unsupported {
                what: "configuration change"
            })
        );
        assert!(demux.push_bytes(&loas(None, b"DDDD")).is_err());
        demux.push_bytes(&loas(Some(&stereo), b"EEEE")).unwrap();
        demux.push_bytes(&loas(None, b"FFFF")).unwrap();
        let mut payloads = Vec::new();
        while let Ok(Some(packet)) = demux.next_packet() {
            assert_eq!(packet.timescale, 44_100);
            payloads.push(packet.data);
        }
        assert_eq!(payloads, [b"AAAA", b"BBBB", b"EEEE", b"FFFF"]);
        assert_eq!(demux.streams().len(), 1);
    }

    #[test]
    fn one_program_round_trips_and_reuses_the_config() {
        let mut mux = LatmMuxer::new();
        mux.add_stream(params()).unwrap();
        mux.write_packet(&Packet::audio(vec![1, 2, 3, 4], 0, 1024, 48_000))
            .unwrap();
        mux.write_packet(&Packet::audio(vec![5, 6], 1024, 1024, 48_000))
            .unwrap();
        let bytes = mux.finish().unwrap();
        let mut demux = LatmDemuxer::new();
        demux.push_bytes(&bytes).unwrap();
        demux.finish_bytes().unwrap();
        let first = demux.next_packet().unwrap().unwrap();
        let second = demux.next_packet().unwrap().unwrap();
        assert_eq!(first.data, vec![1, 2, 3, 4]);
        assert_eq!(first.timescale, 48_000);
        assert_eq!(first.duration, 1024);
        assert_eq!(second.data, vec![5, 6]);
        assert_eq!(second.pts, 1024);
        assert_eq!(demux.streams()[0].params.extra, vec![0x11, 0x88]);
        assert!(demux.next_packet().unwrap().is_none());
    }

    #[test]
    fn ffmpeg_decodes_a_latm_remux_of_its_own_aac() {
        let Some(ffmpeg) = ffmpeg_bin() else {
            if std::env::var_os("AAC_REQUIRE_ORACLES").is_some() {
                panic!("ffmpeg is required");
            }
            eprintln!("skipped ffmpeg latm oracle: ffmpeg was not found");
            return;
        };
        let dir = std::env::temp_dir().join(format!("cutlass-latm-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let adts = dir.join("in.aac");
        let loas = dir.join("out.loas");
        let left = dir.join("in.pcm");
        let right = dir.join("out.pcm");
        let status = std::process::Command::new(&ffmpeg)
            .args([
                "-y",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=1000:sample_rate=48000:duration=0.5",
                "-c:a",
                "aac",
                "-b:a",
                "64k",
                "-f",
                "adts",
            ])
            .arg(&adts)
            .output()
            .unwrap();
        assert!(status.status.success(), "{status:?}");
        let mut adts_demux = crate::AdtsDemuxer::new();
        adts_demux
            .push_bytes(&std::fs::read(&adts).unwrap())
            .unwrap();
        adts_demux.finish_bytes().unwrap();
        let mut mux = LatmMuxer::new();
        mux.add_stream(params()).unwrap();
        while let Some(packet) = adts_demux.next_packet().unwrap() {
            mux.write_packet(&packet).unwrap();
        }
        std::fs::write(&loas, mux.finish().unwrap()).unwrap();
        decode(&ffmpeg, &adts, &left, &[]);
        decode(&ffmpeg, &loas, &right, &["-f", "loas"]);
        assert_eq!(
            std::fs::read(&left).unwrap(),
            std::fs::read(&right).unwrap()
        );
    }

    fn ffmpeg_bin() -> Option<std::path::PathBuf> {
        for candidate in [
            "/opt/homebrew/bin/ffmpeg",
            "/usr/local/bin/ffmpeg",
            "ffmpeg",
        ] {
            let path = std::path::PathBuf::from(candidate);
            if std::process::Command::new(&path)
                .arg("-version")
                .output()
                .is_ok_and(|output| output.status.success())
            {
                return Some(path);
            }
        }
        None
    }

    fn decode(
        ffmpeg: &std::path::Path,
        input: &std::path::Path,
        output: &std::path::Path,
        before: &[&str],
    ) {
        let mut command = std::process::Command::new(ffmpeg);
        command.arg("-y");
        command.args(before);
        command.arg("-i").arg(input);
        command.args(["-f", "s16le", "-ac", "1", "-ar", "48000"]);
        let status = command.arg(output).output().unwrap();
        assert!(status.status.success(), "{status:?}");
    }

    /// An `AudioMuxElement` with its own `StreamMuxConfig` around `asc`,
    /// which is `asc_bits` long, and a one-byte payload.
    fn element_with_config(asc: u32, asc_bits: u32) -> Vec<u8> {
        let mut bits = super::BitOut::new();
        bits.write(0, 1);
        bits.write(0, 1);
        bits.write(1, 1);
        bits.write(0, 6);
        bits.write(0, 4);
        bits.write(0, 3);
        bits.write(asc, asc_bits);
        bits.write(0, 3);
        bits.write(0xFF, 8);
        bits.write(0, 1);
        bits.write(0, 1);
        bits.write(1, 8);
        bits.write(0xAB, 8);
        let element = bits.finish();
        let mut frame = vec![0x56, 0xE0, u8::try_from(element.len()).unwrap_or(0)];
        frame.extend(element);
        frame
    }

    #[test]
    fn explicit_sbr_reports_the_extension_rate_and_twice_the_frame() {
        // Object type 5, core 22.05 kHz stereo, extension 44.1 kHz, then
        // AAC-LC's GASpecificConfig: 25 bits.
        let asc = 0x2B92_0800 >> 7;
        let mut demux = LatmDemuxer::new();
        demux.push_bytes(&element_with_config(asc, 25)).unwrap();
        demux.finish_bytes().unwrap();
        let packet = demux.next_packet().unwrap().unwrap();
        assert_eq!(demux.streams()[0].params.sample_rate, 44_100);
        assert_eq!(packet.timescale, 44_100);
        assert_eq!(packet.duration, 2048);
        assert_eq!(packet.data, vec![0xAB]);
        assert_eq!(
            demux.streams()[0].params.extra,
            vec![0x2B, 0x92, 0x08, 0x00]
        );
        // Plain AAC-LC at 22.05 kHz keeps its rate and frame.
        let mut demux = LatmDemuxer::new();
        demux.push_bytes(&element_with_config(0x1390, 16)).unwrap();
        demux.finish_bytes().unwrap();
        let packet = demux.next_packet().unwrap().unwrap();
        assert_eq!(packet.timescale, 22_050);
        assert_eq!(packet.duration, 1024);
    }

    #[test]
    fn explicit_sbr_configuration_round_trips_without_its_padding() {
        let mut params = CodecParams::audio(CodecId::Aac, 44_100, ChannelLayout::stereo());
        params.extra = vec![0x2B, 0x92, 0x08, 0x00];
        let mut mux = LatmMuxer::new();
        mux.add_stream(params).unwrap();
        mux.write_packet(&Packet::audio(vec![7, 8], 0, 2048, 44_100))
            .unwrap();
        let bytes = mux.finish().unwrap();
        let mut demux = LatmDemuxer::new();
        demux.push_bytes(&bytes).unwrap();
        demux.finish_bytes().unwrap();
        let packet = demux.next_packet().unwrap().unwrap();
        assert_eq!(packet.data, vec![7, 8]);
        assert_eq!(packet.timescale, 44_100);
        assert_eq!(
            demux.streams()[0].params.extra,
            vec![0x2B, 0x92, 0x08, 0x00]
        );
    }

    #[test]
    fn a_second_program_is_rejected() {
        let mut bits = super::BitOut::new();
        bits.write(0, 1);
        bits.write(0, 1);
        bits.write(1, 1);
        bits.write(0, 6);
        bits.write(1, 4);
        let element = bits.finish();
        let mut frame = vec![0x56, 0xE0, 0x00];
        frame[2] = u8::try_from(element.len()).unwrap_or(0);
        frame.extend(element);
        let mut demux = LatmDemuxer::new();
        let err = demux.push_bytes(&frame).unwrap_err();
        assert_eq!(err, CodecError::Unsupported { what: "programs" });
    }

    #[test]
    fn random_bytes_fail_closed() {
        let mut state = 0xA5A5_1357u32;
        for _ in 0..128 {
            let mut demux = LatmDemuxer::new();
            let len = usize::try_from(next_bits(&mut state) % 80).unwrap_or(1) + 1;
            let mut data = vec![0u8; len];
            for byte in &mut data {
                *byte = u8::try_from(next_bits(&mut state) & 0xFF).unwrap_or(0);
            }
            let _ = demux.push_bytes(&data);
            let _ = demux.finish_bytes();
            while demux.next_packet().ok().flatten().is_some() {}
        }
    }

    fn next_bits(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }
}
