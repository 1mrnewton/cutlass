//! AAC-LC raw access-unit decoder.
//!
//! A failed frame leaves overlap, the window memory, and the sample clock as
//! they were. Spectral tools run only after the whole frame has parsed.
//! Prediction in LC, coupling, gain control, and spectral band replication are
//! errors rather than something the decoder skips.

use cutlass_decode::{AudioOutput, CodecError, CodecId, CodecParams, Decoder, Output, Packet, Pcm};

use crate::bits::BitReader;
use crate::config::{AudioConfig, ElementKind};
use crate::filterbank::{FULL_SCALE, Overlap, Sequence, Windows, synthesize};
use crate::huffman::{
    pair_digits, quad_digits, read_escape, read_scale_delta, read_spectral as read_huff,
    signed_pair,
};
use crate::quant::{dequant, pow2_quarter};
use crate::tns::{self, TnsWindow};

const END: u32 = 7;

/// Where the noise generator starts when a decoder opens or is reset.
const NOISE_SEED: u32 = 0x1F2E_3D4C;

pub struct AacDecoder {
    config: AudioConfig,
    windows: Windows,
    overlaps: Vec<Overlap>,
    /// The noise generator behind perceptual noise substitution. It runs on
    /// through every noise band of every channel, element and frame, so no
    /// two bands repeat each other. Like the overlap, a packet works on a
    /// copy that is kept only when the packet decodes.
    noise_state: u32,
    frame_index: u64,
    live: bool,
    /// The last packet's timestamp and timescale, for the frame a drain releases.
    last: Option<(i64, u32)>,
    /// Noise generator state. It runs on across channels and frames, so a
    /// noise band is not the same vector twice.
    noise: u32,
}

impl AacDecoder {
    pub fn open(params: &CodecParams) -> Result<Self, CodecError> {
        let config = AudioConfig::from_params(params)?;
        let windows = Windows::new(config.frame_length)?;
        let overlaps = vec![Overlap::new(config.frame_length); config.layout.len()];
        Ok(Self {
            config,
            windows,
            overlaps,
            noise_state: NOISE_SEED,
            frame_index: 0,
            live: false,
            last: None,
            noise: NOISE_SEED,
        })
    }

    pub fn config(&self) -> &AudioConfig {
        &self.config
    }

    pub fn push_packet(&mut self, packet: &Packet) -> Result<Vec<f32>, CodecError> {
        if packet.data.is_empty() {
            return Err(CodecError::InvalidApi {
                what: "empty packet",
            });
        }
        if packet.data.len() > 8_192 {
            return Err(CodecError::Limit {
                what: "access unit bytes",
            });
        }
        for side in &packet.side {
            match side {
                cutlass_decode::SideData::Config(bytes)
                    if bytes.as_slice() != self.config.asc.as_slice() =>
                {
                    return Err(CodecError::Unsupported {
                        what: "configuration change",
                    });
                }
                cutlass_decode::SideData::Protection { crc, header } => {
                    let found = protection_crc(header.as_deref(), &packet.data, &self.config)?;
                    if found != *crc {
                        return Err(CodecError::Malformed {
                            at_bit: 0,
                            what: "crc",
                        });
                    }
                }
                _ => {}
            }
        }
        let mut scratch = self.overlaps.clone();
        let mut noise_state = self.noise_state;
        let pcm = decode_unit(
            &self.config,
            &self.windows,
            &mut scratch,
            &mut noise_state,
            &packet.data,
        )?;
        self.overlaps = scratch;
        self.noise_state = noise_state;
        self.frame_index = self.frame_index.saturating_add(1);
        self.live = true;
        Ok(pcm)
    }

    pub fn drain_pcm(&mut self) -> Result<Option<Vec<f32>>, CodecError> {
        if !self.live || self.overlaps.iter().all(Overlap::is_silent) {
            self.live = false;
            return Ok(None);
        }
        let mut scratch = self.overlaps.clone();
        let mut channels = Vec::with_capacity(scratch.len());
        for overlap in &mut scratch {
            let seq = overlap.flush_sequence();
            let kbd = overlap.prev_shape_kbd();
            let spec = vec![0.0; self.config.frame_length];
            channels.push(synthesize(&self.windows, overlap, &spec, seq, kbd)?);
            overlap.restart();
        }
        self.overlaps = scratch;
        self.frame_index = self.frame_index.saturating_add(1);
        self.live = false;
        Ok(Some(interleave(&channels)))
    }

    pub fn reset_state(&mut self) {
        let frame = self.config.frame_length;
        self.overlaps = vec![Overlap::new(frame); self.config.layout.len()];
        self.noise_state = NOISE_SEED;
        self.frame_index = 0;
        self.live = false;
        self.last = None;
        self.noise = NOISE_SEED;
    }

    pub fn frame_index(&self) -> u64 {
        self.frame_index
    }

    pub fn codec_id(&self) -> CodecId {
        CodecId::Aac
    }
}

fn decode_unit(
    config: &AudioConfig,
    windows: &Windows,
    overlaps: &mut [Overlap],
    noise_state: &mut u32,
    data: &[u8],
) -> Result<Vec<f32>, CodecError> {
    let mut bits = BitReader::new(data);
    let mut channels = Vec::new();
    let mut produced = 0usize;
    let mut seen = 0usize;
    while bits.bits_left() >= 3 {
        seen += 1;
        if seen > 32 {
            return Err(CodecError::Limit { what: "elements" });
        }
        let id = bits.read(3)?;
        if id == END {
            break;
        }
        match id {
            0 => {
                expect(config, &mut produced, ElementKind::Sce, &bits)?;
                channels.push(decode_single(&mut bits, config, noise_state)?);
            }
            1 => {
                expect(config, &mut produced, ElementKind::Cpe, &bits)?;
                let pair = decode_pair(&mut bits, config, noise_state)?;
                channels.extend(pair);
            }
            2 => {
                return Err(CodecError::Unsupported { what: "coupling" });
            }
            3 => {
                expect(config, &mut produced, ElementKind::Lfe, &bits)?;
                channels.push(decode_single(&mut bits, config, noise_state)?);
            }
            4 => skip_data(&mut bits)?,
            5 => {
                return Err(CodecError::Unsupported {
                    what: "program config",
                });
            }
            6 => skip_fill(&mut bits)?,
            _ => {
                return Err(malformed(&bits, "element"));
            }
        }
    }
    if produced != config.elements.len() {
        return Err(malformed(&bits, "channel"));
    }
    if channels.len() != overlaps.len() {
        return Err(malformed(&bits, "channel"));
    }
    let mut pcm = Vec::with_capacity(channels.len());
    for (channel, overlap) in channels.iter().zip(overlaps.iter_mut()) {
        let mut spec = channel.spec.clone();
        for bin in &mut spec {
            *bin /= FULL_SCALE;
        }
        pcm.push(synthesize(
            windows,
            overlap,
            &spec,
            channel.ics.seq,
            channel.ics.kbd,
        )?);
    }
    Ok(interleave(&pcm))
}

fn expect(
    config: &AudioConfig,
    produced: &mut usize,
    kind: ElementKind,
    bits: &BitReader<'_>,
) -> Result<(), CodecError> {
    match config.elements.get(*produced) {
        Some(expected) if *expected == kind => {
            *produced += 1;
            Ok(())
        }
        _ => Err(malformed(bits, "element")),
    }
}

#[derive(Clone)]
struct Ics {
    seq: Sequence,
    kbd: bool,
    max_sfb: usize,
    groups: Vec<usize>,
    short: bool,
}

struct Channel {
    spec: Vec<f32>,
    ics: Ics,
    books: Vec<u8>,
    scales: Vec<i32>,
    tns: Vec<TnsWindow>,
}

fn decode_single(
    bits: &mut BitReader<'_>,
    config: &AudioConfig,
    noise_state: &mut u32,
) -> Result<Channel, CodecError> {
    let _tag = bits.read(4)?;
    let mut channel = decode_ics(bits, config, None)?;
    if channel.books.iter().any(|book| *book == 14 || *book == 15) {
        return Err(malformed(bits, "intensity"));
    }
    apply_noise(config, &mut channel, None, noise_state)?;
    apply_tns_channel(config, &mut channel)?;
    Ok(channel)
}

fn decode_pair(
    bits: &mut BitReader<'_>,
    config: &AudioConfig,
    noise_state: &mut u32,
) -> Result<Vec<Channel>, CodecError> {
    let _tag = bits.read(4)?;
    let common = bits.read(1)? == 1;
    let (shared, ms) = if common {
        let ics = read_ics_info(bits, config)?;
        let ms = read_ms(bits, &ics)?;
        (Some(ics), ms)
    } else {
        (None, Vec::new())
    };
    let mut left = decode_ics(bits, config, shared.clone())?;
    let mut right = decode_ics(bits, config, shared)?;
    // The left channel draws all of its noise before the right channel
    // draws any, so the two never share a stretch of the generator.
    apply_noise(config, &mut left, None, noise_state)?;
    if common {
        check_common_window(&left, &right)?;
        apply_noise(config, &mut right, Some((&left, &ms)), noise_state)?;
        apply_stereo(config, &mut left, &mut right, &ms)?;
    } else {
        apply_noise(config, &mut right, None, noise_state)?;
    }
    apply_tns_channel(config, &mut left)?;
    apply_tns_channel(config, &mut right)?;
    Ok(vec![left, right])
}

fn decode_ics(
    bits: &mut BitReader<'_>,
    config: &AudioConfig,
    shared: Option<Ics>,
) -> Result<Channel, CodecError> {
    let global_gain = bits.read(8)?;
    let ics = if let Some(shared) = shared {
        shared
    } else {
        read_ics_info(bits, config)?
    };
    let bands = config.bands(ics.short)?;
    let num_swb = bands.len().saturating_sub(1);
    if ics.max_sfb > num_swb {
        return Err(malformed(bits, "scale factor band"));
    }
    let books = read_sections(bits, &ics)?;
    let scales = read_scales(bits, global_gain, &ics, &books)?;
    let mut quant = vec![0i32; config.frame_length];
    let pulses = if bits.read(1)? == 1 {
        if ics.short {
            return Err(malformed(bits, "pulse"));
        }
        read_pulses(bits, bands, config.frame_length)?
    } else {
        Vec::new()
    };
    let tns_present = bits.read(1)? == 1;
    let tns = if tns_present {
        let windows = if ics.short { 8 } else { 1 };
        tns::read_tns(bits, windows, ics.short)?
    } else {
        Vec::new()
    };
    if bits.read(1)? == 1 {
        return Err(CodecError::Unsupported {
            what: "gain control",
        });
    }
    decode_coefficients(bits, &ics, &books, bands, &mut quant)?;
    add_pulses(&mut quant, &pulses);
    let spec = dequantize(&quant, &ics, &books, &scales, bands);
    Ok(Channel {
        spec,
        ics,
        books,
        scales,
        tns,
    })
}

fn read_ics_info(bits: &mut BitReader<'_>, config: &AudioConfig) -> Result<Ics, CodecError> {
    if bits.read(1)? != 0 {
        return Err(malformed(bits, "ics reserved"));
    }
    let seq = Sequence::from_bits(bits.read(2)?)?;
    let kbd = bits.read(1)? == 1;
    let short = seq == Sequence::EightShort;
    let max_sfb = bits.read(if short { 4 } else { 6 })? as usize;
    let groups = if short {
        group_lengths(bits.read(7)?)
    } else {
        if bits.read(1)? == 1 {
            return Err(malformed(bits, "prediction"));
        }
        vec![1]
    };
    if short && config.frame_length != 1024 && config.frame_length != 960 {
        return Err(CodecError::Unsupported {
            what: "frame length",
        });
    }
    Ok(Ics {
        seq,
        kbd,
        max_sfb,
        groups,
        short,
    })
}

fn group_lengths(grouping: u32) -> Vec<usize> {
    let mut lengths = Vec::new();
    let mut len = 1usize;
    for shift in (0..7).rev() {
        if (grouping >> shift) & 1 == 1 {
            len += 1;
        } else {
            lengths.push(len);
            len = 1;
        }
    }
    lengths.push(len);
    lengths
}

fn read_ms(bits: &mut BitReader<'_>, ics: &Ics) -> Result<Vec<bool>, CodecError> {
    let count = ics.groups.len() * ics.max_sfb;
    match bits.read(2)? {
        0 => Ok(vec![false; count]),
        2 => Ok(vec![true; count]),
        1 => {
            let mut mask = Vec::with_capacity(count);
            for _ in 0..count {
                mask.push(bits.read(1)? == 1);
            }
            Ok(mask)
        }
        _ => Err(malformed(bits, "ms mask")),
    }
}

fn read_sections(bits: &mut BitReader<'_>, ics: &Ics) -> Result<Vec<u8>, CodecError> {
    if ics.max_sfb == 0 {
        return Ok(Vec::new());
    }
    let mut books = vec![0u8; ics.groups.len() * ics.max_sfb];
    let sect_bits = if ics.short { 3 } else { 5 };
    let escape = (1u32 << sect_bits) - 1;
    for slot in books.chunks_mut(ics.max_sfb) {
        let mut sfb = 0usize;
        while sfb < ics.max_sfb {
            let book = u8::try_from(bits.read(4)?).unwrap_or(255);
            if book == 12 || book > 15 {
                return Err(malformed(bits, "codebook"));
            }
            let mut len = 0usize;
            loop {
                let incr = bits.read(sect_bits)? as usize;
                len += incr;
                if len > ics.max_sfb {
                    return Err(malformed(bits, "section"));
                }
                if u32::try_from(incr).unwrap_or(escape) != escape {
                    break;
                }
                if incr == 0 {
                    return Err(malformed(bits, "section"));
                }
            }
            if len == 0 || sfb + len > ics.max_sfb {
                return Err(malformed(bits, "section"));
            }
            for book_slot in slot.iter_mut().skip(sfb).take(len) {
                *book_slot = book;
            }
            sfb += len;
        }
    }
    Ok(books)
}

fn read_scales(
    bits: &mut BitReader<'_>,
    global_gain: u32,
    ics: &Ics,
    books: &[u8],
) -> Result<Vec<i32>, CodecError> {
    let mut scales = vec![0i32; books.len()];
    let mut sf = i32::try_from(global_gain).unwrap_or(0);
    let mut noise = sf - 90;
    let mut noise_pcm = true;
    let mut intensity = 0i32;
    for (index, &book) in books.iter().enumerate() {
        match book {
            0 => {}
            13 => {
                if noise_pcm {
                    noise += i32::try_from(bits.read(9)?).unwrap_or(0) - 256;
                    noise_pcm = false;
                } else {
                    noise += read_scale_delta(bits)?;
                }
                if !(-100..=155).contains(&noise) {
                    return Err(malformed(bits, "scale factor"));
                }
                scales[index] = noise;
            }
            14 | 15 => {
                intensity += read_scale_delta(bits)?;
                if !(-155..=100).contains(&intensity) {
                    return Err(malformed(bits, "scale factor"));
                }
                scales[index] = intensity;
            }
            _ => {
                sf += read_scale_delta(bits)?;
                if !(0..=255).contains(&sf) {
                    return Err(malformed(bits, "scale factor"));
                }
                scales[index] = sf;
            }
        }
    }
    let _ = ics;
    Ok(scales)
}

/// Pulse positions and amplitudes. They are read before the spectral data
/// and added to it once it is decoded.
fn read_pulses(
    bits: &mut BitReader<'_>,
    bands: &[u16],
    frame: usize,
) -> Result<Vec<(usize, i32)>, CodecError> {
    let count = bits.read(2)? as usize + 1;
    let start = bits.read(6)? as usize;
    let Some(&origin) = bands.get(start) else {
        return Err(malformed(bits, "pulse"));
    };
    let mut pos = i32::from(origin);
    let mut pulses = Vec::with_capacity(count);
    for _ in 0..count {
        pos += i32::try_from(bits.read(5)?).unwrap_or(0);
        let amp = i32::try_from(bits.read(4)?).unwrap_or(0);
        let Some(bin) = usize::try_from(pos).ok().filter(|bin| *bin < frame) else {
            return Err(malformed(bits, "pulse"));
        };
        pulses.push((bin, amp));
    }
    Ok(pulses)
}

fn add_pulses(quant: &mut [i32], pulses: &[(usize, i32)]) {
    for &(bin, amp) in pulses {
        if quant[bin] > 0 {
            quant[bin] += amp;
        } else {
            quant[bin] -= amp;
        }
    }
}

fn decode_coefficients(
    bits: &mut BitReader<'_>,
    ics: &Ics,
    books: &[u8],
    bands: &[u16],
    quant: &mut [i32],
) -> Result<(), CodecError> {
    let bins = if ics.short {
        quant.len() / 8
    } else {
        quant.len()
    };
    let mut windows_at = 0usize;
    for (group, group_len) in ics.groups.iter().copied().enumerate() {
        for sfb in 0..ics.max_sfb {
            let book = books[group * ics.max_sfb + sfb];
            let start = usize::from(*bands.get(sfb).ok_or(malformed(bits, "scale factor band"))?);
            let end = usize::from(
                *bands
                    .get(sfb + 1)
                    .ok_or(malformed(bits, "scale factor band"))?,
            );
            if end < start || end > bins {
                return Err(malformed(bits, "scale factor band"));
            }
            for window in 0..group_len {
                let offset = (windows_at + window) * bins;
                let dest = quant
                    .get_mut(offset + start..offset + end)
                    .ok_or(malformed(bits, "spectral"))?;
                read_band(bits, book, dest)?;
            }
        }
        windows_at += group_len;
    }
    Ok(())
}

fn read_band(bits: &mut BitReader<'_>, book: u8, dest: &mut [i32]) -> Result<(), CodecError> {
    match book {
        0 | 13 | 14 | 15 => Ok(()),
        1 | 2 => read_quads(bits, book, dest, true),
        3 | 4 => read_quads(bits, book, dest, false),
        5 | 6 => read_pairs(bits, book, dest, 9, false),
        7 | 8 => read_pairs(bits, book, dest, 8, false),
        9 | 10 => read_pairs(bits, book, dest, 13, false),
        11 => read_pairs(bits, book, dest, 17, true),
        _ => Err(malformed(bits, "codebook")),
    }
}

fn read_quads(
    bits: &mut BitReader<'_>,
    book: u8,
    dest: &mut [i32],
    signed: bool,
) -> Result<(), CodecError> {
    if !dest.len().is_multiple_of(4) {
        return Err(malformed(bits, "spectral"));
    }
    for chunk in dest.chunks_mut(4) {
        let index = read_huff(bits, usize::from(book - 1))?;
        let digits = quad_digits(index);
        for (slot, digit) in chunk.iter_mut().zip(digits) {
            let mut value = if signed { digit - 1 } else { digit };
            if !signed && value != 0 && bits.read(1)? == 1 {
                value = -value;
            }
            *slot = value;
        }
    }
    Ok(())
}

fn read_pairs(
    bits: &mut BitReader<'_>,
    book: u8,
    dest: &mut [i32],
    modulus: i32,
    escape: bool,
) -> Result<(), CodecError> {
    if !dest.len().is_multiple_of(2) {
        return Err(malformed(bits, "spectral"));
    }
    for chunk in dest.chunks_mut(2) {
        let index = read_huff(bits, usize::from(book - 1))?;
        let digits = if book == 5 || book == 6 {
            signed_pair(index)
        } else {
            pair_digits(index, modulus)
        };
        let mut values = digits;
        let mut signs = [1i32, 1];
        if book != 5 && book != 6 {
            for (value, sign) in values.iter().zip(signs.iter_mut()) {
                if *value != 0 && bits.read(1)? == 1 {
                    *sign = -1;
                }
            }
            if escape {
                for value in &mut values {
                    if *value == 16 {
                        *value = read_escape(bits)?;
                    }
                }
            }
        }
        chunk[0] = values[0] * signs[0];
        chunk[1] = values[1] * signs[1];
    }
    Ok(())
}

fn dequantize(quant: &[i32], ics: &Ics, books: &[u8], scales: &[i32], bands: &[u16]) -> Vec<f32> {
    let mut spec = vec![0.0; quant.len()];
    let bins = if ics.short {
        quant.len() / 8
    } else {
        quant.len()
    };
    let mut windows_at = 0usize;
    for (group, group_len) in ics.groups.iter().copied().enumerate() {
        for sfb in 0..ics.max_sfb {
            let index = group * ics.max_sfb + sfb;
            let book = books[index];
            if !(1..=11).contains(&book) {
                continue;
            }
            let start = usize::from(bands[sfb]);
            let end = usize::from(bands[sfb + 1]);
            let scale = scales[index];
            for window in 0..group_len {
                let offset = (windows_at + window) * bins;
                for bin in start..end {
                    spec[offset + bin] = dequant(quant[offset + bin], scale);
                }
            }
        }
        windows_at += group_len;
    }
    spec
}

fn apply_tns_channel(config: &AudioConfig, channel: &mut Channel) -> Result<(), CodecError> {
    if channel.tns.is_empty() {
        return Ok(());
    }
    let bands = config.bands(channel.ics.short)?;
    let window_bins = if channel.ics.short {
        config.frame_length / 8
    } else {
        config.frame_length
    };
    tns::apply(
        &mut channel.spec,
        &channel.tns,
        bands,
        config.tns_max_bands(channel.ics.short),
        channel.ics.max_sfb,
        window_bins,
    );
    Ok(())
}

/// Fills the channel's noise bands (codebook 13).
///
/// `partner` is the left channel of a common-window pair and its mid/side
/// mask, given when `channel` is the right one. Where the mask is set on a
/// band that is noise in both channels the noise is correlated (ISO/IEC
/// 14496-3 4.6.13.3): the right band is the left band's noise at the right
/// band's own energy, and the generator does not advance. Every other band
/// draws fresh values from `state`.
fn apply_noise(
    config: &AudioConfig,
    channel: &mut Channel,
    partner: Option<(&Channel, &[bool])>,
    state: &mut u32,
) -> Result<(), CodecError> {
    let bands = config.bands(channel.ics.short)?;
    let bins = window_bins(channel);
    let groups = channel.ics.groups.clone();
    let max_sfb = channel.ics.max_sfb;
    let mut windows_at = 0usize;
    for (group, group_len) in groups.into_iter().enumerate() {
        for sfb in 0..max_sfb {
            let index = group * max_sfb + sfb;
            let book = channel.books[index];
            if book != 13 {
                continue;
            }
            let scale = pow2_quarter(channel.scales[index]);
            let (start, end) = band_bins(bands, sfb);
            let source = partner.and_then(|(left, ms)| {
                let correlated = ms.get(index).copied().unwrap_or(false)
                    && left.books.get(index).copied() == Some(13);
                correlated.then_some(left)
            });
            for window in 0..group_len {
                let offset = (windows_at + window) * bins;
                let band = offset + start..offset + end;
                match source {
                    Some(left) => {
                        let left_scale = pow2_quarter(left.scales[index]);
                        let ratio = if left_scale.abs() > 1.0e-12 {
                            scale / left_scale
                        } else {
                            0.0
                        };
                        for (dest, sample) in
                            channel.spec[band.clone()].iter_mut().zip(&left.spec[band])
                        {
                            *dest = sample * ratio;
                        }
                    }
                    None => fill_noise(state, scale, &mut channel.spec[band]),
                }
            }
        }
        windows_at += group_len;
    }
    Ok(())
}

fn check_common_window(left: &Channel, right: &Channel) -> Result<(), CodecError> {
    if left.ics.max_sfb != right.ics.max_sfb || left.ics.groups != right.ics.groups {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "common window",
        });
    }
    Ok(())
}

/// Intensity and mid/side for a common-window pair. Noise bands are already
/// filled.
fn apply_stereo(
    config: &AudioConfig,
    left: &mut Channel,
    right: &mut Channel,
    ms: &[bool],
) -> Result<(), CodecError> {
    check_common_window(left, right)?;
    let bands = config.bands(left.ics.short)?;
    let bins = window_bins(left);
    let groups = left.ics.groups.clone();
    let max_sfb = left.ics.max_sfb;
    let mut windows_at = 0usize;
    for (group, group_len) in groups.into_iter().enumerate() {
        for sfb in 0..max_sfb {
            let index = group * max_sfb + sfb;
            let left_book = left.books[index];
            let right_book = right.books[index];
            let ms_used = ms.get(index).copied().unwrap_or(false);
            let (start, end) = band_bins(bands, sfb);
            for window in 0..group_len {
                let offset = (windows_at + window) * bins;
                let left_band = offset + start..offset + end;
                let right_band = left_band.clone();
                mix_band(BandMix {
                    left,
                    right,
                    left_band,
                    right_band,
                    left_book,
                    right_book,
                    index,
                    ms_used,
                })?;
            }
        }
        windows_at += group_len;
    }
    Ok(())
}

struct BandMix<'a> {
    left: &'a mut Channel,
    right: &'a mut Channel,
    left_band: std::ops::Range<usize>,
    right_band: std::ops::Range<usize>,
    left_book: u8,
    right_book: u8,
    index: usize,
    ms_used: bool,
}

fn mix_band(mix: BandMix<'_>) -> Result<(), CodecError> {
    let BandMix {
        left,
        right,
        left_band,
        right_band,
        left_book,
        right_book,
        index,
        ms_used,
    } = mix;
    if left_book == 14 || left_book == 15 {
        return Err(CodecError::Malformed {
            at_bit: 0,
            what: "intensity",
        });
    }
    if right_book == 14 || right_book == 15 {
        // The intensity position is a gain of 0.5^(position / 4), with no
        // scale-factor offset.
        let mut scale = pow2_quarter(-right.scales[index]);
        if right_book == 14 {
            scale = -scale;
        }
        if ms_used {
            scale = -scale;
        }
        let source = left.spec[left_band].to_vec();
        for (dest, sample) in right.spec[right_band].iter_mut().zip(source) {
            *dest = sample * scale;
        }
        return Ok(());
    }
    // Mid/side leaves a band alone when either side of it is noise.
    if ms_used && left_book != 13 && right_book != 13 {
        let mid = left.spec[left_band.clone()].to_vec();
        let side = right.spec[right_band.clone()].to_vec();
        for (dest, (left_sample, right_sample)) in
            left.spec[left_band].iter_mut().zip(mid.iter().zip(&side))
        {
            *dest = left_sample + right_sample;
        }
        for (dest, (left_sample, right_sample)) in
            right.spec[right_band].iter_mut().zip(mid.iter().zip(side))
        {
            *dest = left_sample - right_sample;
        }
    }
    Ok(())
}

fn window_bins(channel: &Channel) -> usize {
    if channel.ics.short {
        channel.spec.len() / 8
    } else {
        channel.spec.len()
    }
}

fn band_bins(bands: &[u16], sfb: usize) -> (usize, usize) {
    (usize::from(bands[sfb]), usize::from(bands[sfb + 1]))
}

/// Draws one value per line from the generator and scales the band to an
/// energy of `scale` squared.
///
/// The standard leaves the generator open. This is the linear congruential
/// one FFmpeg uses, read the same way (the whole state as a signed number),
/// so a stream's noise can be compared with FFmpeg's sample for sample.
fn fill_noise(state: &mut u32, scale: f32, dest: &mut [f32]) {
    let mut energy = 0.0f64;
    for sample in dest.iter_mut() {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let unit = i32::from_ne_bytes(state.to_ne_bytes()) as f32;
        *sample = unit;
        energy += f64::from(unit) * f64::from(unit);
    }
    let gain = if energy <= 0.0 {
        0.0
    } else {
        f64::from(scale) / energy.sqrt()
    };
    for sample in dest {
        *sample = (f64::from(*sample) * gain) as f32;
    }
}

fn skip_data(bits: &mut BitReader<'_>) -> Result<(), CodecError> {
    let _tag = bits.read(4)?;
    let align = bits.read(1)? == 1;
    let mut count = bits.read(8)?;
    if count == 255 {
        count += bits.read(8)?;
    }
    if count > 512 {
        return Err(CodecError::Limit {
            what: "data stream",
        });
    }
    if align {
        bits.byte_align()?;
    }
    for _ in 0..count {
        let _byte = bits.read(8)?;
    }
    Ok(())
}

fn skip_fill(bits: &mut BitReader<'_>) -> Result<(), CodecError> {
    let mut count = bits.read(4)?;
    if count == 15 {
        let escape = bits.read(8)?;
        count = count + escape - 1;
    }
    if count > 270 {
        return Err(CodecError::Limit { what: "fill" });
    }
    let payload_bits = usize::try_from(count).unwrap_or(0) * 8;
    if bits.bits_left() < payload_bits {
        return Err(CodecError::Truncated {
            at_bit: bits.position() as u64,
            what: "fill",
        });
    }
    if payload_bits >= 4 {
        let extension = bits.read(4)?;
        if extension == 13 || extension == 14 {
            return Err(CodecError::Unsupported { what: "sbr" });
        }
        let rest = payload_bits - 4;
        if rest > 0 {
            skip_bits(bits, rest)?;
        }
    }
    Ok(())
}

/// CRC-16, polynomial x^16 + x^15 + x^2 + 1, register starting at `0xFFFF`.
///
/// ISO/IEC 13818-7 points this at ISO/IEC 11172-3. A single-block ADTS CRC
/// covers the 56 header bits and then, per element, the first 192 bits after
/// `id_syn_ele` (128 more from the second channel stream of a pair). A
/// multi-block raw CRC omits the header. Short elements are zero-padded to
/// that length. Data-stream elements are covered in full.
pub fn protection_crc(
    header: Option<&[u8]>,
    raw: &[u8],
    config: &AudioConfig,
) -> Result<u16, CodecError> {
    let mut crc = Crc16::new();
    if let Some(header) = header {
        if header.len() != 7 {
            return Err(CodecError::InvalidApi {
                what: "adts header",
            });
        }
        for byte in header {
            for shift in (0..8).rev() {
                crc.bit((byte >> shift) & 1);
            }
        }
    }
    let mut bits = BitReader::new(raw);
    let mut seen = 0usize;
    while bits.bits_left() >= 3 {
        seen += 1;
        if seen > 32 {
            return Err(CodecError::Limit { what: "elements" });
        }
        let id = bits.read(3)?;
        if id == END {
            break;
        }
        let after = bits.position();
        match id {
            0 | 3 => {
                // Only the element's length matters here, so its noise
                // comes from a generator that is thrown away.
                let mut unused = NOISE_SEED;
                let _ = decode_single(&mut bits, config, &mut unused)?;
                crc.cover(raw, after, bits.position(), 192);
            }
            1 => {
                let second = consume_pair(&mut bits, config)?;
                crc.cover(raw, after, bits.position(), 192);
                crc.cover(raw, second, bits.position(), 128);
            }
            4 => {
                skip_data(&mut bits)?;
                crc.cover(raw, after, bits.position(), bits.position() - after);
            }
            2 => return Err(CodecError::Unsupported { what: "coupling" }),
            5 => {
                return Err(CodecError::Unsupported {
                    what: "program config",
                });
            }
            6 => skip_fill(&mut bits)?,
            _ => return Err(malformed(&bits, "element")),
        }
    }
    Ok(crc.finish())
}

fn consume_pair(bits: &mut BitReader<'_>, config: &AudioConfig) -> Result<usize, CodecError> {
    let _tag = bits.read(4)?;
    let common = bits.read(1)? == 1;
    let shared = if common {
        let ics = read_ics_info(bits, config)?;
        let _ms = read_ms(bits, &ics)?;
        Some(ics)
    } else {
        None
    };
    let _left = decode_ics(bits, config, shared.clone())?;
    let second = bits.position();
    let _right = decode_ics(bits, config, shared)?;
    Ok(second)
}

struct Crc16 {
    reg: u16,
}

impl Crc16 {
    fn new() -> Self {
        Self { reg: 0xFFFF }
    }

    fn bit(&mut self, bit: u8) {
        let out = (self.reg >> 15) & 1;
        self.reg <<= 1;
        if out ^ u16::from(bit & 1) != 0 {
            self.reg ^= 0x8005;
        }
    }

    fn cover(&mut self, data: &[u8], start: usize, end: usize, width: usize) {
        let available = end.saturating_sub(start);
        let take = available.min(width);
        for index in 0..take {
            let at = start + index;
            let byte = data.get(at / 8).copied().unwrap_or(0);
            let shift = 7 - (at % 8);
            self.bit((byte >> shift) & 1);
        }
        for _ in take..width {
            self.bit(0);
        }
    }

    fn finish(self) -> u16 {
        self.reg
    }
}

fn skip_bits(bits: &mut BitReader<'_>, mut count: usize) -> Result<(), CodecError> {
    while count > 0 {
        let take = u32::try_from(count.min(24)).unwrap_or(24);
        let _ = bits.read(take)?;
        count -= take as usize;
    }
    Ok(())
}

fn interleave(channels: &[Vec<f32>]) -> Vec<f32> {
    let Some(first) = channels.first() else {
        return Vec::new();
    };
    let mut out = vec![0.0; first.len() * channels.len()];
    for (channel, pcm) in channels.iter().enumerate() {
        for (index, sample) in pcm.iter().enumerate() {
            out[index * channels.len() + channel] = *sample;
        }
    }
    out
}

fn malformed(bits: &BitReader<'_>, what: &'static str) -> CodecError {
    CodecError::Malformed {
        at_bit: bits.position() as u64,
        what,
    }
}

/// Largest sample a decoded frame may hold. Full scale is 1; a frame far
/// past it came from a stream this decoder misread.
const LOUDEST: f32 = 4.0;

impl AacDecoder {
    /// One frame of PCM, stamped with the packet that carried it. A packet
    /// with no clock is stamped with the frame count since the last reset.
    ///
    /// A frame with a sample that is not finite or is past [`LOUDEST`] is
    /// silence marked concealed, and the overlap is cleared so the next
    /// frame does not inherit it. A misread stream is then quiet, not a
    /// burst at full volume.
    fn output(
        &mut self,
        mut samples: Vec<f32>,
        index: u64,
        packet: Option<(i64, u32)>,
    ) -> Result<AudioOutput, CodecError> {
        let concealed = samples
            .iter()
            .any(|sample| !sample.is_finite() || sample.abs() > LOUDEST);
        if concealed {
            samples.fill(0.0);
            let frame = self.config.frame_length;
            self.overlaps = vec![Overlap::new(frame); self.config.layout.len()];
        }
        let pcm = Pcm::from_f32(self.config.sample_rate, self.config.layout.clone(), samples)
            .map_err(|_| CodecError::Limit { what: "pcm" })?;
        let frame = u64::try_from(self.config.frame_length).unwrap_or(0);
        let (pts, timescale) = packet.filter(|(_, timescale)| *timescale > 0).unwrap_or((
            i64::try_from(index.saturating_mul(frame)).unwrap_or(i64::MAX),
            self.config.sample_rate,
        ));
        Ok(AudioOutput {
            pcm,
            pts,
            timescale,
            skip_leading: 0,
            skip_trailing: 0,
            concealed,
        })
    }
}

impl Decoder for AacDecoder {
    fn codec(&self) -> CodecId {
        CodecId::Aac
    }

    fn push(&mut self, packet: &Packet) -> Result<Vec<Output>, CodecError> {
        let samples = self.push_packet(packet)?;
        let index = self.frame_index.saturating_sub(1);
        let stamp = Some((packet.pts, packet.timescale));
        self.last = stamp;
        Ok(vec![Output::Audio(self.output(samples, index, stamp)?)])
    }

    fn drain(&mut self) -> Result<Vec<Output>, CodecError> {
        let Some(samples) = self.drain_pcm()? else {
            return Ok(Vec::new());
        };
        let index = self.frame_index.saturating_sub(1);
        // The drained frame follows the last packet by one frame.
        let frame = i64::try_from(self.config.frame_length).unwrap_or(0);
        let stamp = self
            .last
            .filter(|(_, timescale)| *timescale > 0)
            .map(|(pts, timescale)| {
                let step = frame
                    .saturating_mul(i64::from(timescale))
                    .checked_div(i64::from(self.config.sample_rate.max(1)))
                    .unwrap_or(0);
                (pts.saturating_add(step), timescale)
            });
        Ok(vec![Output::Audio(self.output(samples, index, stamp)?)])
    }

    fn reset(&mut self) {
        self.reset_state();
    }
}

/// How often each decoder tool appears in an access unit. The oracle tests
/// use it to prove a fixture still exercises the tools it is there for.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Census {
    pub tns_filters: usize,
    pub long_tns_filters: usize,
    pub noise_bands: usize,
    pub intensity_bands: usize,
    pub ms_bands: usize,
    pub short_channels: usize,
}

#[cfg(test)]
impl Census {
    pub(crate) fn add(&mut self, other: Census) {
        self.tns_filters += other.tns_filters;
        self.long_tns_filters += other.long_tns_filters;
        self.noise_bands += other.noise_bands;
        self.intensity_bands += other.intensity_bands;
        self.ms_bands += other.ms_bands;
        self.short_channels += other.short_channels;
    }

    fn channel(&mut self, channel: &Channel) {
        let filters = channel
            .tns
            .iter()
            .flat_map(|window| &window.filters)
            .filter(|filter| filter.order > 0)
            .count();
        self.tns_filters += filters;
        if !channel.ics.short {
            self.long_tns_filters += filters;
        }
        self.noise_bands += channel.books.iter().filter(|book| **book == 13).count();
        self.intensity_bands += channel
            .books
            .iter()
            .filter(|book| **book == 14 || **book == 15)
            .count();
        self.short_channels += usize::from(channel.ics.short);
    }
}

#[cfg(test)]
impl AacDecoder {
    /// Moves the noise generator, to show what does and does not depend on it.
    pub(crate) fn set_noise_state(&mut self, state: u32) {
        self.noise_state = state;
    }

    pub(crate) fn noise_state(&self) -> u32 {
        self.noise_state
    }
}

/// Parses one access unit of single and pair elements and counts its tools.
#[cfg(test)]
pub(crate) fn census(config: &AudioConfig, data: &[u8]) -> Result<Census, CodecError> {
    let mut bits = BitReader::new(data);
    let mut found = Census::default();
    while bits.bits_left() >= 3 {
        match bits.read(3)? {
            0 | 3 => {
                let _tag = bits.read(4)?;
                found.channel(&decode_ics(&mut bits, config, None)?);
            }
            1 => {
                let _tag = bits.read(4)?;
                let shared = if bits.read(1)? == 1 {
                    let ics = read_ics_info(&mut bits, config)?;
                    let ms = read_ms(&mut bits, &ics)?;
                    found.ms_bands += ms.iter().filter(|used| **used).count();
                    Some(ics)
                } else {
                    None
                };
                found.channel(&decode_ics(&mut bits, config, shared.clone())?);
                found.channel(&decode_ics(&mut bits, config, shared)?);
            }
            4 => skip_data(&mut bits)?,
            6 => skip_fill(&mut bits)?,
            _ => break,
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::group_lengths;
    use crate::bits::{BitSink, BitWriter};
    use crate::decode::AacDecoder;
    use cutlass_decode::{
        ChannelLayout, CodecError, CodecId, CodecParams, DecodeFactory, Decoder, Output, Packet,
        SideData,
    };

    #[test]
    fn a_frame_far_past_full_scale_is_concealed_as_silence() {
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = AacDecoder::open(&params).unwrap();
        let frame = decoder.config().frame_length;
        let quiet = decoder.output(vec![0.5; frame], 0, None).unwrap();
        assert!(!quiet.concealed);
        let mut loud = vec![0.25; frame];
        loud[7] = 1_000.0;
        let loud = decoder.output(loud, 1, None).unwrap();
        assert!(loud.concealed);
        assert!(
            loud.pcm
                .as_f32()
                .unwrap()
                .iter()
                .all(|sample| *sample == 0.0)
        );
        let broken = decoder.output(vec![f32::NAN; frame], 2, None).unwrap();
        assert!(broken.concealed);
    }

    #[test]
    fn grouping_bits_follow_transmission_order() {
        assert_eq!(group_lengths(0), vec![1, 1, 1, 1, 1, 1, 1, 1]);
        assert_eq!(group_lengths(0b111_1111), vec![8]);
        assert_eq!(group_lengths(0b100_0000), vec![2, 1, 1, 1, 1, 1, 1]);
    }

    fn silent_frame() -> Vec<u8> {
        let mut writer = BitWriter::with_cap(16);
        writer.write_bits(0, 3).unwrap();
        writer.write_bits(0, 4).unwrap();
        writer.write_bits(0, 8).unwrap();
        writer.write_bits(0, 1).unwrap();
        writer.write_bits(0, 2).unwrap();
        writer.write_bits(0, 1).unwrap();
        writer.write_bits(0, 6).unwrap();
        writer.write_bits(0, 1).unwrap();
        writer.write_bits(0, 1).unwrap();
        writer.write_bits(0, 1).unwrap();
        writer.write_bits(0, 1).unwrap();
        writer.write_bits(7, 3).unwrap();
        writer.finish()
    }

    fn put(writer: &mut BitWriter, value: u32, width: u32) {
        writer.write_bits(value, width).unwrap();
    }

    /// One long channel stream whose only section is band 0, four lines
    /// wide at 48 kHz. `scale` is the band's scale-factor field as written.
    struct Band {
        gain: u32,
        book: u32,
        scale: (u32, u8),
        quad: Option<[i32; 4]>,
        pulse: Option<(u32, u32)>,
    }

    fn write_band(writer: &mut BitWriter, band: &Band, info: bool) {
        put(writer, band.gain, 8);
        if info {
            put(writer, 0, 1);
            put(writer, 0, 2);
            put(writer, 0, 1);
            put(writer, 1, 6);
            put(writer, 0, 1);
        }
        put(writer, band.book, 4);
        put(writer, 1, 5);
        put(writer, band.scale.0, u32::from(band.scale.1));
        match band.pulse {
            Some((offset, amp)) => {
                put(writer, 1, 1);
                put(writer, 0, 2);
                put(writer, 0, 6);
                put(writer, offset, 5);
                put(writer, amp, 4);
            }
            None => put(writer, 0, 1),
        }
        put(writer, 0, 1);
        put(writer, 0, 1);
        if let Some(quad) = band.quad {
            let index = crate::huffman::quad_index(quad.map(|value| value + 1));
            let (code, len) = crate::huffman::spectral_code(0, index).unwrap();
            put(writer, code, u32::from(len));
        }
    }

    fn mono_unit(band: &Band) -> Vec<f32> {
        let mut writer = BitWriter::with_cap(64);
        put(&mut writer, 0, 3);
        put(&mut writer, 0, 4);
        write_band(&mut writer, band, true);
        put(&mut writer, 7, 3);
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = AacDecoder::open(&params).unwrap();
        let packet = Packet::audio(writer.finish(), 0, 1024, 48_000);
        decoder.push_packet(&packet).unwrap()
    }

    fn scale(delta: i32) -> (u32, u8) {
        crate::huffman::scale_code(delta).unwrap()
    }

    /// A common-window pair whose right band is intensity-coded from the
    /// left. The position scales the left band by 0.5^(position / 4).
    #[test]
    fn intensity_scales_the_left_band_by_its_position() {
        for (position, gain) in [(0, 1.0f32), (4, 0.5), (-8, 4.0)] {
            let mut writer = BitWriter::with_cap(64);
            put(&mut writer, 1, 3);
            put(&mut writer, 0, 4);
            put(&mut writer, 1, 1);
            put(&mut writer, 0, 1);
            put(&mut writer, 0, 2);
            put(&mut writer, 0, 1);
            put(&mut writer, 1, 6);
            put(&mut writer, 0, 1);
            put(&mut writer, 0, 2);
            let left = Band {
                gain: 160,
                book: 1,
                scale: scale(0),
                quad: Some([1, 0, -1, 0]),
                pulse: None,
            };
            let right = Band {
                gain: 160,
                book: 15,
                scale: scale(position),
                quad: None,
                pulse: None,
            };
            write_band(&mut writer, &left, false);
            write_band(&mut writer, &right, false);
            put(&mut writer, 7, 3);
            let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::stereo());
            let mut decoder = AacDecoder::open(&params).unwrap();
            let packet = Packet::audio(writer.finish(), 0, 1024, 48_000);
            let pcm = decoder.push_packet(&packet).unwrap();
            let peak = pcm
                .iter()
                .step_by(2)
                .fold(0.0f32, |max, s| max.max(s.abs()));
            assert!(peak > 1.0e-3 && peak < 1.0, "{peak}");
            for [left, right] in pcm.as_chunks::<2>().0 {
                assert!(
                    (right - left * gain).abs() <= peak * 1.0e-5,
                    "position {position}: {left} {right}"
                );
            }
        }
    }

    /// Pulse data is read before the spectral data and added to it after.
    #[test]
    fn pulses_add_to_the_decoded_lines() {
        let pulsed = mono_unit(&Band {
            gain: 160,
            book: 1,
            scale: scale(0),
            quad: Some([1, 0, 0, 0]),
            pulse: Some((1, 1)),
        });
        let plain = mono_unit(&Band {
            gain: 160,
            book: 1,
            scale: scale(0),
            quad: Some([1, -1, 0, 0]),
            pulse: None,
        });
        let peak = plain.iter().fold(0.0f32, |max, s| max.max(s.abs()));
        assert!(peak > 1.0e-3);
        for (a, b) in pulsed.iter().zip(&plain) {
            assert!((a - b).abs() <= peak * 1.0e-5, "{a} {b}");
        }
    }

    /// The first noise energy is an offset from `global_gain - 90`, so four
    /// more steps of global gain double the noise.
    #[test]
    fn the_first_noise_energy_follows_the_global_gain() {
        let noise = |gain| {
            mono_unit(&Band {
                gain,
                book: 13,
                scale: (256, 9),
                quad: None,
                pulse: None,
            })
        };
        let quiet = noise(150);
        let loud = noise(154);
        let peak = quiet.iter().fold(0.0f32, |max, s| max.max(s.abs()));
        assert!(peak > 1.0e-4 && peak < 1.0, "{peak}");
        for (a, b) in quiet.iter().zip(&loud) {
            assert!((b - 2.0 * a).abs() <= peak * 1.0e-5, "{a} {b}");
        }
    }

    /// One pair element holding band 0 as noise in both channels, at the
    /// given noise energies. `ms` is the mid/side flag of the band, or
    /// `None` for two channels without a common window.
    fn noise_pair(ms: Option<bool>, left_gain: u32, right_gain: u32) -> Vec<u8> {
        let mut writer = BitWriter::with_cap(64);
        put(&mut writer, 1, 3);
        put(&mut writer, 0, 4);
        if let Some(ms) = ms {
            put(&mut writer, 1, 1);
            put(&mut writer, 0, 1);
            put(&mut writer, 0, 2);
            put(&mut writer, 0, 1);
            put(&mut writer, 1, 6);
            put(&mut writer, 0, 1);
            put(&mut writer, 1, 2);
            put(&mut writer, u32::from(ms), 1);
        } else {
            put(&mut writer, 0, 1);
        }
        for gain in [left_gain, right_gain] {
            let band = Band {
                gain,
                book: 13,
                scale: (256, 9),
                quad: None,
                pulse: None,
            };
            write_band(&mut writer, &band, ms.is_none());
        }
        put(&mut writer, 7, 3);
        writer.finish()
    }

    /// The spectra of a pair element, decoded with the given generator state.
    fn pair_spectra(unit: &[u8], state: &mut u32) -> (Vec<f32>, Vec<f32>) {
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::stereo());
        let decoder = AacDecoder::open(&params).unwrap();
        let mut bits = crate::bits::BitReader::new(unit);
        assert_eq!(bits.read(3).unwrap(), 1);
        let pair = super::decode_pair(&mut bits, decoder.config(), state).unwrap();
        (pair[0].spec.clone(), pair[1].spec.clone())
    }

    fn energy(band: &[f32]) -> f64 {
        band.iter().map(|s| f64::from(*s) * f64::from(*s)).sum()
    }

    /// Without the mid/side flag the two channels of a pair draw different
    /// noise, each at its own energy of `2^(noise_nrg / 2)`.
    #[test]
    fn uncorrelated_stereo_noise_differs_between_the_channels() {
        for ms in [None, Some(false)] {
            let mut state = super::NOISE_SEED;
            let (left, right) = pair_spectra(&noise_pair(ms, 150, 154), &mut state);
            assert_ne!(state, super::NOISE_SEED);
            assert!(left[..4].iter().all(|s| *s != 0.0));
            assert!(left[4..].iter().all(|s| *s == 0.0));
            assert!(right[4..].iter().all(|s| *s == 0.0));
            // noise_nrg is global_gain - 90: 60 and 64.
            let left_energy = energy(&left[..4]);
            let right_energy = energy(&right[..4]);
            assert!((left_energy / 2f64.powi(30) - 1.0).abs() < 1.0e-5);
            assert!((right_energy / 2f64.powi(32) - 1.0).abs() < 1.0e-5);
            // Not the same shape at another level: the normalized cross
            // product of two independent draws is well short of one.
            let dot: f64 = left[..4]
                .iter()
                .zip(&right[..4])
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            let likeness = dot.abs() / (left_energy * right_energy).sqrt();
            assert!(likeness < 0.99, "{ms:?} {likeness}");
        }
    }

    /// With the mid/side flag set on a band that is noise in both channels,
    /// the right channel repeats the left channel's noise at its own energy
    /// and takes nothing from the generator.
    #[test]
    fn correlated_stereo_noise_mirrors_the_left_channel() {
        let mut state = super::NOISE_SEED;
        let (left, right) = pair_spectra(&noise_pair(Some(true), 150, 154), &mut state);
        assert!(left[..4].iter().all(|s| *s != 0.0));
        for (l, r) in left[..4].iter().zip(&right[..4]) {
            assert!((r - 2.0 * l).abs() <= l.abs() * 1.0e-5, "{l} {r}");
        }
        let mut left_only = super::NOISE_SEED;
        let mut scratch = [0.0f32; 4];
        super::fill_noise(&mut left_only, 1.0, &mut scratch);
        assert_eq!(state, left_only);
    }

    /// The same bits decoded twice in a row give different noise, because
    /// the generator carries on from where the last element stopped.
    #[test]
    fn noise_differs_from_one_element_to_the_next() {
        let unit = noise_pair(None, 150, 150);
        let mut state = super::NOISE_SEED;
        let (first, _) = pair_spectra(&unit, &mut state);
        let after_first = state;
        let (second, _) = pair_spectra(&unit, &mut state);
        assert_ne!(first[..4], second[..4]);
        assert_ne!(state, after_first);
        let mut again = super::NOISE_SEED;
        assert_eq!(pair_spectra(&unit, &mut again).0, first);
    }

    fn noise_unit(tail: u32) -> Vec<u8> {
        let mut writer = BitWriter::with_cap(64);
        put(&mut writer, 0, 3);
        put(&mut writer, 0, 4);
        let band = Band {
            gain: 150,
            book: 13,
            scale: (256, 9),
            quad: None,
            pulse: None,
        };
        write_band(&mut writer, &band, true);
        put(&mut writer, tail, 3);
        writer.finish()
    }

    /// The decoder keeps the generator across packets, a packet that fails
    /// after drawing noise leaves it alone, and a reset puts it back.
    #[test]
    fn the_noise_state_is_kept_across_packets_and_not_by_a_failed_one() {
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let good = Packet::audio(noise_unit(7), 0, 1024, 48_000);
        // The same noise band, then a coupling element the decoder refuses.
        let bad = Packet::audio(noise_unit(2), 0, 1024, 48_000);

        let mut plain = AacDecoder::open(&params).unwrap();
        let first = plain.push_packet(&good).unwrap();
        let after_one = plain.noise_state();
        assert_ne!(after_one, super::NOISE_SEED);
        let second = plain.push_packet(&good).unwrap();
        assert_ne!(plain.noise_state(), after_one);

        let mut tested = AacDecoder::open(&params).unwrap();
        assert_eq!(
            tested.push_packet(&bad).unwrap_err(),
            CodecError::Unsupported { what: "coupling" }
        );
        assert_eq!(tested.noise_state(), super::NOISE_SEED);
        assert_eq!(tested.frame_index(), 0);
        assert_eq!(tested.push_packet(&good).unwrap(), first);
        assert!(tested.push_packet(&bad).is_err());
        assert_eq!(tested.noise_state(), after_one);
        assert_eq!(tested.push_packet(&good).unwrap(), second);

        tested.reset_state();
        assert_eq!(tested.noise_state(), super::NOISE_SEED);
        assert_eq!(tested.push_packet(&good).unwrap(), first);
    }

    /// The second frame of a repeated noise packet is not the first frame's
    /// noise again: what it adds to the overlap differs from a decoder
    /// whose generator was put back to the seed.
    #[test]
    fn a_repeated_packet_does_not_repeat_its_noise() {
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let good = Packet::audio(noise_unit(7), 0, 1024, 48_000);
        let mut running = AacDecoder::open(&params).unwrap();
        let mut rewound = AacDecoder::open(&params).unwrap();
        assert_eq!(
            running.push_packet(&good).unwrap(),
            rewound.push_packet(&good).unwrap()
        );
        rewound.set_noise_state(super::NOISE_SEED);
        let a = running.push_packet(&good).unwrap();
        let b = rewound.push_packet(&good).unwrap();
        let peak = a.iter().fold(0.0f32, |max, s| max.max(s.abs()));
        let apart = a
            .iter()
            .zip(&b)
            .fold(0.0f32, |max, (x, y)| max.max((x - y).abs()));
        assert!(apart > peak * 0.1, "{apart} {peak}");
    }

    const NOISE_BAND: Band = Band {
        gain: 150,
        book: 13,
        scale: (256, 9),
        quad: None,
        pulse: None,
    };

    /// A common-window pair with the same noise band in both channels.
    fn pair_output(ms_mask_present: u32) -> Vec<f32> {
        let mut writer = BitWriter::with_cap(64);
        put(&mut writer, 1, 3);
        put(&mut writer, 0, 4);
        put(&mut writer, 1, 1);
        put(&mut writer, 0, 1);
        put(&mut writer, 0, 2);
        put(&mut writer, 0, 1);
        put(&mut writer, 1, 6);
        put(&mut writer, 0, 1);
        put(&mut writer, ms_mask_present, 2);
        write_band(&mut writer, &NOISE_BAND, false);
        write_band(&mut writer, &NOISE_BAND, false);
        put(&mut writer, 7, 3);
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::stereo());
        let mut decoder = AacDecoder::open(&params).unwrap();
        let packet = Packet::audio(writer.finish(), 0, 1024, 48_000);
        decoder.push_packet(&packet).unwrap()
    }

    /// ISO/IEC 14496-3, 4.6.13.3: each channel draws its own noise, and the
    /// mid/side flag of a band makes the pair share one vector.
    #[test]
    fn a_pair_shares_noise_only_under_the_mid_side_flag() {
        let shared = pair_output(2);
        let peak = shared.iter().fold(0.0f32, |max, s| max.max(s.abs()));
        assert!(peak > 1.0e-4, "{peak}");
        for [left, right] in shared.as_chunks::<2>().0 {
            assert!((left - right).abs() <= peak * 1.0e-5, "{left} {right}");
        }
        let separate = pair_output(0);
        let apart = separate
            .as_chunks::<2>()
            .0
            .iter()
            .fold(0.0f32, |max, [left, right]| max.max((left - right).abs()));
        assert!(apart > peak * 1.0e-2, "{apart} {peak}");
    }

    /// The same access unit three times: the second and third frames carry
    /// the same band energy but not the same noise.
    #[test]
    fn a_noise_band_is_a_new_vector_in_every_frame() {
        let mut writer = BitWriter::with_cap(64);
        put(&mut writer, 0, 3);
        put(&mut writer, 0, 4);
        write_band(&mut writer, &NOISE_BAND, true);
        put(&mut writer, 7, 3);
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = AacDecoder::open(&params).unwrap();
        let packet = Packet::audio(writer.finish(), 0, 1024, 48_000);
        decoder.push_packet(&packet).unwrap();
        let second = decoder.push_packet(&packet).unwrap();
        let third = decoder.push_packet(&packet).unwrap();
        let peak = second.iter().fold(0.0f32, |max, s| max.max(s.abs()));
        assert!(peak > 1.0e-4, "{peak}");
        let apart = second
            .iter()
            .zip(&third)
            .fold(0.0f32, |max, (a, b)| max.max((a - b).abs()));
        assert!(apart > peak * 1.0e-2, "{apart} {peak}");
        // A reset starts the generator again, so a seek decodes the same.
        decoder.reset_state();
        decoder.push_packet(&packet).unwrap();
        assert_eq!(decoder.push_packet(&packet).unwrap(), second);
    }

    /// A start window with one noise band, a drain, then the short window
    /// that follows a start window in the stream.
    #[test]
    fn the_unit_after_a_drain_decodes_whatever_its_window_sequence() {
        let mut start = BitWriter::with_cap(64);
        for (value, width) in [
            (0, 3),
            (0, 4),
            (150, 8),
            (0, 1),
            (1, 2),
            (0, 1),
            (1, 6),
            (0, 1),
        ] {
            put(&mut start, value, width);
        }
        for (value, width) in [(13, 4), (1, 5), (256, 9), (0, 1), (0, 1), (0, 1), (7, 3)] {
            put(&mut start, value, width);
        }
        let mut short = BitWriter::with_cap(64);
        for (value, width) in [
            (0, 3),
            (0, 4),
            (0, 8),
            (0, 1),
            (2, 2),
            (0, 1),
            (0, 4),
            (0, 7),
        ] {
            put(&mut short, value, width);
        }
        for (value, width) in [(0, 1), (0, 1), (0, 1), (7, 3)] {
            put(&mut short, value, width);
        }
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = AacDecoder::open(&params).unwrap();
        let start = Packet::audio(start.finish(), 0, 1024, 48_000);
        let short = Packet::audio(short.finish(), 1024, 1024, 48_000);
        decoder.push_packet(&start).unwrap();
        assert!(decoder.drain_pcm().unwrap().is_some());
        assert_eq!(decoder.push_packet(&short).unwrap().len(), 1024);
    }

    /// A packet lost between a short window and its stop window: the long
    /// units after it decode, as FFmpeg decodes them, instead of failing
    /// until the stream happens to switch to short windows again.
    #[test]
    fn long_units_after_a_lost_stop_window_decode() {
        let mut start = BitWriter::with_cap(64);
        for (value, width) in [
            (0, 3),
            (0, 4),
            (150, 8),
            (0, 1),
            (1, 2),
            (0, 1),
            (1, 6),
            (0, 1),
        ] {
            put(&mut start, value, width);
        }
        for (value, width) in [(13, 4), (1, 5), (256, 9), (0, 1), (0, 1), (0, 1), (7, 3)] {
            put(&mut start, value, width);
        }
        let mut short = BitWriter::with_cap(64);
        for (value, width) in [
            (0, 3),
            (0, 4),
            (0, 8),
            (0, 1),
            (2, 2),
            (0, 1),
            (0, 4),
            (0, 7),
        ] {
            put(&mut short, value, width);
        }
        for (value, width) in [(0, 1), (0, 1), (0, 1), (7, 3)] {
            put(&mut short, value, width);
        }
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = AacDecoder::open(&params).unwrap();
        decoder
            .push_packet(&Packet::audio(start.finish(), 0, 1024, 48_000))
            .unwrap();
        decoder
            .push_packet(&Packet::audio(short.finish(), 1024, 1024, 48_000))
            .unwrap();
        let long = Packet::audio(silent_frame(), 2048, 1024, 48_000);
        for _ in 0..3 {
            assert_eq!(decoder.push_packet(&long).unwrap().len(), 1024);
        }
    }

    fn refuse_platform(_params: &CodecParams) -> Result<Box<dyn Decoder>, CodecError> {
        Err(CodecError::Unsupported {
            what: "platform aac",
        })
    }

    #[test]
    fn factory_decodes_aac_after_a_platform_refusal() {
        let mut factory = DecodeFactory::new();
        factory.register(CodecId::Aac, refuse_platform);
        crate::register_decoders(&mut factory);
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = factory.open(&params).expect("aac");
        let packet = Packet::audio(silent_frame(), 0, 1024, 48_000);
        let out = decoder.push(&packet).expect("push");
        let Output::Audio(audio) = &out[0] else {
            panic!("pcm");
        };
        assert_eq!(out.len(), 1);
        assert_eq!(audio.pcm.samples, 1024);
        let samples = audio.pcm.as_f32().expect("f32");
        assert!(samples.iter().all(|sample| sample.abs() < 1.0e-6));
        assert!(decoder.drain().expect("drain").is_empty());
    }

    #[test]
    fn a_silent_frame_decodes_to_one_frame_of_zeros() {
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = AacDecoder::open(&params).unwrap();
        let packet = Packet::audio(silent_frame(), 0, 1024, 48_000);
        let pcm = decoder.push_packet(&packet).unwrap();
        assert_eq!(pcm.len(), 1024);
        assert!(pcm.iter().all(|sample| sample.abs() < 1.0e-6));
        assert!(decoder.drain_pcm().unwrap().is_none());
    }

    #[test]
    fn a_wrong_crc_does_not_advance_the_decoder() {
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = AacDecoder::open(&params).unwrap();
        let raw = silent_frame();
        let header = [0xFFu8, 0xF0, 0x4C, 0x40, 0x00, 0x1F, 0xFC];
        let crc = super::protection_crc(Some(&header), &raw, decoder.config()).unwrap();
        let mut packet = Packet::audio(raw, 0, 1024, 48_000);
        packet.side.push(SideData::Protection {
            crc: crc ^ 1,
            header: Some(header.to_vec()),
        });
        let err = decoder.push_packet(&packet).unwrap_err();
        assert_eq!(
            err,
            CodecError::Malformed {
                at_bit: 0,
                what: "crc"
            }
        );
        assert_eq!(decoder.frame_index(), 0);
        packet.side.clear();
        packet.side.push(SideData::Protection {
            crc,
            header: Some(header.to_vec()),
        });
        assert_eq!(decoder.push_packet(&packet).unwrap().len(), 1024);
    }

    #[test]
    fn a_truncated_frame_keeps_the_decoder() {
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
        let mut decoder = AacDecoder::open(&params).unwrap();
        let packet = Packet::audio(vec![0x00, 0x00], 0, 1024, 48_000);
        assert!(decoder.push_packet(&packet).is_err());
        assert_eq!(decoder.frame_index(), 0);
    }

    #[test]
    fn random_access_units_fail_closed() {
        let mut state = 0xA5A5_1357u32;
        let mut failures = 0u32;
        for _ in 0..256 {
            let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::mono());
            let mut decoder = AacDecoder::open(&params).unwrap();
            let len = (next(&mut state) % 64) + 1;
            let mut data = Vec::new();
            for _ in 0..len {
                data.push((next(&mut state) & 0xFF) as u8);
            }
            let before = decoder.frame_index();
            match decoder.push_packet(&Packet::audio(data, 0, 1024, 48_000)) {
                Ok(pcm) => {
                    assert_eq!(pcm.len(), 1024);
                    assert!(pcm.iter().all(|sample| sample.is_finite()));
                }
                Err(_) => {
                    assert_eq!(decoder.frame_index(), before);
                    failures += 1;
                }
            }
        }
        assert!(failures > 200, "{failures}");
    }

    /// Thirty minutes of deterministic garbage. `cargo test --release -- --ignored
    /// thirty_minute_decoder_campaign --nocapture` records the run.
    #[test]
    #[ignore]
    fn thirty_minute_decoder_campaign() {
        let started = std::time::Instant::now();
        let mut state = 0xC0FF_EE01u32;
        let mut packets = 0u64;
        let mut failures = 0u64;
        let params = CodecParams::audio(CodecId::Aac, 48_000, ChannelLayout::stereo());
        let mut decoder = AacDecoder::open(&params).unwrap();
        while started.elapsed() < std::time::Duration::from_secs(30 * 60) {
            let len = usize::try_from(next(&mut state) % 512).unwrap_or(1) + 1;
            let mut data = vec![0u8; len];
            for byte in &mut data {
                *byte = u8::try_from(next(&mut state) & 0xFF).unwrap_or(0);
            }
            let before = decoder.frame_index();
            match decoder.push_packet(&Packet::audio(data, 0, 1024, 48_000)) {
                Ok(pcm) => {
                    assert_eq!(pcm.len(), 2048);
                    assert!(pcm.iter().all(|sample| sample.is_finite()));
                }
                Err(_) => {
                    assert_eq!(decoder.frame_index(), before);
                    failures += 1;
                    decoder = AacDecoder::open(&params).unwrap();
                }
            }
            packets += 1;
        }
        eprintln!("aac campaign packets={packets} failures={failures}");
        assert!(packets > 1_000);
    }

    fn next(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }
}
