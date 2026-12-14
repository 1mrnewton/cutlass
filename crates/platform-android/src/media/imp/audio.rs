//! MediaCodec AAC decode, behind the Rust decoder.
//!
//! The phone registers this after the Rust AAC decoder, so it decodes only
//! the streams that decoder declines: HE-AAC v1 and v2, whose spectral band
//! replication and parametric stereo the Rust decoder does not do yet.
//! Every Android device has to decode both.
//!
//! A stream opens with its AudioSpecificConfig in `csd-0`, and opens only
//! with one: without it there is nothing the Rust decoder declined. Raw
//! access units go in; interleaved samples come out as `f32`, at the rate
//! and channel count the codec's output format names, which for HE-AAC is
//! twice the core rate the config starts with.
//!
//! MediaCodec decodes on its own threads, so samples can leave a few pushes
//! after their unit went in. `drain` sends end of stream, waits for every
//! sample, then flushes so the next push starts again.

use std::time::{Duration, Instant};

use cutlass_decode::{
    AudioOutput, ChannelLayout, CodecError, CodecId, CodecParams, Decoder, Output, Packet, Pcm,
};

use super::ndk::{BufferInfo, Codec, Dequeued, FLAG_CODEC_CONFIG, FLAG_END_OF_STREAM, Format};
use crate::media::clock::{self, Clock};

/// The type MediaCodec decodes AAC under.
const MIME: &std::ffi::CStr = c"audio/mp4a-latm";

/// `AudioFormat.ENCODING_PCM_16BIT` and `ENCODING_PCM_FLOAT`.
const PCM_16: i32 = 2;
const PCM_FLOAT: i32 = 4;

/// Longest a push waits for the codec to free an input buffer.
const INPUT_WAIT: Duration = Duration::from_secs(5);

/// Longest a drain waits for the last samples.
const DRAIN_WAIT: Duration = Duration::from_secs(10);

/// How long one wait for output lasts while the codec is busy.
const POLL_US: i64 = 2_000;

/// Largest access unit handed over: AAC's is 6144 bits a channel, and eight
/// channels stay well under this.
const MAX_PACKET: usize = 64 * 1024;

pub struct AudioDecoder {
    codec: Codec,
    /// The AudioSpecificConfig, sent again after a flush.
    config: Vec<u8>,
    send_config: bool,
    /// The output as the codec last named it.
    rate: u32,
    layout: ChannelLayout,
    encoding: i32,
    clock: Clock<i64>,
    timescale: u32,
    /// A unit went in since the last drain.
    fed: bool,
}

pub fn open_audio_decoder(params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
    Ok(Box::new(AudioDecoder::open(params)?))
}

impl AudioDecoder {
    fn open(params: &CodecParams) -> Result<Self, CodecError> {
        if params.codec != CodecId::Aac || params.extra.is_empty() {
            return Err(CodecError::Unsupported {
                what: "mediacodec aac",
            });
        }
        let channels = params.layout.as_ref().map_or(2, ChannelLayout::len);
        let layout = layout_of(channels)?;
        let rate = params.sample_rate.max(1);
        let mut codec = Codec::by_type(MIME, false).ok_or(CodecError::Unsupported {
            what: "mediacodec aac",
        })?;
        let format = Format::new().ok_or(CodecError::Unsupported {
            what: "mediacodec aac",
        })?;
        format.set_str(c"mime", MIME);
        format.set_i32(c"sample-rate", i32::try_from(rate).unwrap_or(48_000));
        format.set_i32(c"channel-count", i32::try_from(channels).unwrap_or(2));
        format.set_i32(c"is-adts", 0);
        // Asked for; a codec that cannot says so in its output format.
        format.set_i32(c"pcm-encoding", PCM_FLOAT);
        format.set_buffer(c"csd-0", &params.extra);
        if codec.configure(&format, false).is_err() || codec.start().is_err() {
            return Err(CodecError::Unsupported {
                what: "mediacodec aac",
            });
        }
        Ok(Self {
            codec,
            config: params.extra.clone(),
            send_config: false,
            rate,
            layout,
            encoding: PCM_16,
            clock: Clock::new(),
            timescale: rate,
            fed: false,
        })
    }
}

impl Decoder for AudioDecoder {
    fn codec(&self) -> CodecId {
        CodecId::Aac
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        if packet.data.is_empty() {
            return Err(CodecError::InvalidApi {
                what: "empty packet",
            });
        }
        if packet.data.len() > MAX_PACKET {
            return Err(CodecError::Limit {
                what: "access unit bytes",
            });
        }
        if packet.timescale > 0 {
            self.timescale = packet.timescale;
        }
        let mut out = Vec::new();
        if self.send_config {
            let config = self.config.clone();
            self.queue(&config, 0, FLAG_CODEC_CONFIG, &mut out)?;
            self.send_config = false;
        }
        let micros = clock::to_micros(packet.pts, self.timescale);
        self.clock.insert(micros, packet.pts);
        self.queue(&packet.data, micros, 0, &mut out)?;
        while self.take(0, &mut out)? {}
        self.fed = true;
        Ok(out)
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        if !self.fed {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        let result = self.finish(&mut out);
        self.restart();
        result.map(|()| out)
    }

    fn reset(&mut self) {
        self.restart();
    }
}

impl AudioDecoder {
    /// Queue `bytes` in the next free input buffer, taking samples while
    /// the codec is full.
    fn queue(
        &mut self,
        bytes: &[u8],
        micros: i64,
        flags: u32,
        out: &mut Vec<Output>,
    ) -> Result<(), CodecError> {
        let index = self.input_slot(out)?;
        let written = self
            .codec
            .with_input(index, |buffer| {
                let target = buffer.get_mut(..bytes.len())?;
                target.copy_from_slice(bytes);
                Some(bytes.len())
            })
            .flatten()
            .ok_or(CodecError::Limit {
                what: "mediacodec input buffer",
            })?;
        self.codec
            .queue_input(index, written, micros, flags)
            .map_err(|_| refused())
    }

    fn input_slot(&mut self, out: &mut Vec<Output>) -> Result<usize, CodecError> {
        let start = Instant::now();
        loop {
            if let Some(index) = self.codec.input_slot(0).map_err(|_| refused())? {
                return Ok(index);
            }
            if !self.take(POLL_US, out)? && start.elapsed() > INPUT_WAIT {
                return Err(stalled());
            }
        }
    }

    /// End of stream, then every sample up to it.
    fn finish(&mut self, out: &mut Vec<Output>) -> Result<(), CodecError> {
        let index = self.input_slot(out)?;
        self.codec
            .queue_input(index, 0, 0, FLAG_END_OF_STREAM)
            .map_err(|_| refused())?;
        let start = Instant::now();
        loop {
            match self.next_output(POLL_US * 5, out)? {
                Taken::Ended => return Ok(()),
                Taken::Something => {}
                Taken::Nothing if start.elapsed() > DRAIN_WAIT => return Err(stalled()),
                Taken::Nothing => {}
            }
        }
    }

    /// True when the codec gave something, so the caller should ask again.
    fn take(&mut self, timeout_us: i64, out: &mut Vec<Output>) -> Result<bool, CodecError> {
        Ok(!matches!(
            self.next_output(timeout_us, out)?,
            Taken::Nothing
        ))
    }

    fn next_output(&mut self, timeout_us: i64, out: &mut Vec<Output>) -> Result<Taken, CodecError> {
        match self.codec.dequeue_output(timeout_us) {
            Dequeued::TryAgain => Ok(Taken::Nothing),
            Dequeued::FormatChanged => {
                self.read_format()?;
                Ok(Taken::Something)
            }
            Dequeued::Failed(_) => Err(refused()),
            Dequeued::Buffer { index, info } => {
                let ended = info.flags & FLAG_END_OF_STREAM != 0;
                let sound = if info.size > 0 && info.flags & FLAG_CODEC_CONFIG == 0 {
                    Some(self.sound(index, info))
                } else {
                    None
                };
                self.codec.release_output(index);
                if let Some(sound) = sound {
                    out.push(Output::Audio(sound?));
                }
                Ok(if ended {
                    Taken::Ended
                } else {
                    Taken::Something
                })
            }
        }
    }

    fn read_format(&mut self) -> Result<(), CodecError> {
        let format = self.codec.output_format().ok_or(CodecError::Malformed {
            at_bit: 0,
            what: "mediacodec output format",
        })?;
        if let Some(rate) = format
            .i32(c"sample-rate")
            .and_then(|rate| u32::try_from(rate).ok())
            && rate > 0
        {
            self.rate = rate;
        }
        if let Some(channels) = format
            .i32(c"channel-count")
            .and_then(|count| usize::try_from(count).ok())
        {
            self.layout = layout_of(channels)?;
        }
        self.encoding = format.i32(c"pcm-encoding").unwrap_or(PCM_16);
        Ok(())
    }

    fn sound(&mut self, index: usize, info: BufferInfo) -> Result<AudioOutput, CodecError> {
        let encoding = self.encoding;
        let samples = self
            .codec
            .with_output(index, info, |bytes| to_f32(bytes, encoding))
            .ok_or(CodecError::Malformed {
                at_bit: 0,
                what: "mediacodec output buffer",
            })??;
        let channels = self.layout.len().max(1);
        let whole = samples.len() - samples.len() % channels;
        let mut samples = samples;
        samples.truncate(whole);
        let pcm = Pcm::from_f32(self.rate, self.layout.clone(), samples)
            .map_err(|_| CodecError::Limit { what: "pcm" })?;
        let micros = info.presentation_us;
        let pts = self
            .clock
            .take(micros)
            .unwrap_or_else(|| clock::from_micros(micros, self.timescale));
        Ok(AudioOutput {
            pcm,
            pts,
            timescale: self.timescale,
            skip_leading: 0,
            skip_trailing: 0,
            concealed: false,
        })
    }

    /// Flush so the next push starts a new stream, with the config again.
    fn restart(&mut self) {
        let _ = self.codec.flush();
        self.clock.clear();
        self.send_config = true;
        self.fed = false;
    }
}

enum Taken {
    Nothing,
    Something,
    Ended,
}

/// Speakers for `channels` as Android lays them out, which is the wave
/// order: mono, stereo, 5.1 and 7.1, by their WAVEFORMATEXTENSIBLE masks.
fn layout_of(channels: usize) -> Result<ChannelLayout, CodecError> {
    let mask = match channels {
        1 => 0x4,
        2 => 0x3,
        6 => 0x3f,
        8 => 0x63f,
        _ => {
            return Err(CodecError::Unsupported {
                what: "mediacodec channel count",
            });
        }
    };
    ChannelLayout::from_wave_mask(mask).map_err(|_| CodecError::Unsupported {
        what: "mediacodec channel count",
    })
}

/// Interleaved samples from the codec's bytes, as floats.
fn to_f32(bytes: &[u8], encoding: i32) -> Result<Vec<f32>, CodecError> {
    match encoding {
        PCM_FLOAT => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()),
        PCM_16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32_768.0)
            .collect()),
        _ => Err(CodecError::Unsupported {
            what: "mediacodec pcm encoding",
        }),
    }
}

fn refused() -> CodecError {
    CodecError::Malformed {
        at_bit: 0,
        what: "mediacodec refused the unit",
    }
}

fn stalled() -> CodecError {
    CodecError::Malformed {
        at_bit: 0,
        what: "mediacodec stopped taking units",
    }
}
