//! `moov` and the sample tables it owns.
//!
//! Edit lists are stored on the track. They are not applied to packet timestamps.

use cutlass_container::DisplayQuarter;
use std::collections::BTreeMap;

use crate::index::{
    self, Allowance, ChunkMap, CtsRun, Framing, Grouped, Run, Sample, Sizes, Sync, Tables,
};
use crate::legacy::{
    AudioParams, CodecId, Edit, Error, Gapless, MediaKind, Stream, StreamParams, Timescale,
    VideoParams,
};
use crate::limits::{MAX_EDITS, MAX_SAMPLES, MAX_TABLE_ROWS, MAX_TRACKS};
use crate::parse::{self, Reader};
use crate::stsd::{self, SampleDesc};

const FIXED_ONE: i32 = 1 << 16;
const IDENTITY: [i32; 9] = [FIXED_ONE, 0, 0, 0, FIXED_ONE, 0, 0, 0, 1 << 30];

#[derive(Clone, Copy)]
pub struct Trex {
    pub duration: u32,
    pub size: u32,
    pub flags: u32,
}

pub struct BuiltTrack {
    pub stream: Stream,
    pub matrix: [i32; 9],
    pub samples: Vec<Sample>,
    pub no_sync: bool,
    pub self_contained: bool,
}

pub struct Built {
    pub timescale: u32,
    pub duration: u64,
    /// `mvhd`'s creation time as it is stored.
    pub created: u64,
    pub matrix: [i32; 9],
    pub tracks: Vec<BuiltTrack>,
    /// Beside `tracks`: the packets of a constant-size audio track, whose
    /// `samples` stay empty.
    pub grouped: Vec<Option<Grouped>>,
    /// Fragment defaults by track id. The first row for a track counts.
    pub trex: BTreeMap<u32, Trex>,
    pub fragmented: bool,
}

struct Draft {
    id: u32,
    timescale: u32,
    language: [u8; 3],
    handler: [u8; 4],
    duration: u64,
    width: u32,
    height: u32,
    entries: Vec<SampleDesc>,
    stts: Vec<Run>,
    ctts: Vec<CtsRun>,
    stsc: Vec<ChunkMap>,
    sizes: Sizes,
    chunks: Vec<u64>,
    sync: Sync,
    partial_sync: Vec<u32>,
    edits: Vec<Edit>,
    refs_in_file: Vec<bool>,
    matrix: [i32; 9],
}

pub fn parse_moov(
    payload: &[u8],
    allowance: &mut Allowance,
    budget: &mut u32,
    depth: u32,
) -> Result<Built, Error> {
    let depth = parse::enter(depth)?;
    let mut note = None;
    let mut built = Built {
        timescale: 0,
        duration: 0,
        created: 0,
        matrix: IDENTITY,
        tracks: Vec::new(),
        grouped: Vec::new(),
        trex: BTreeMap::new(),
        fragmented: false,
    };
    for atom in parse::atoms(payload, 0, budget)? {
        match &atom.kind {
            b"mvhd" => parse_mvhd(atom.payload, &mut built)?,
            b"trak" => {
                if built.tracks.len() >= MAX_TRACKS {
                    return Err(Error::Limit {
                        what: "tracks",
                        value: u64::try_from(built.tracks.len()).unwrap_or(u64::MAX),
                    });
                }
                let (track, grouped) = parse_trak(atom.payload, allowance, budget, depth)?;
                built.tracks.push(track);
                built.grouped.push(grouped);
            }
            b"mvex" => {
                built.fragmented = true;
                parse_mvex(atom.payload, &mut built, budget, depth)?;
            }
            b"udta" => note = note.or_else(|| crate::smpb::in_udta(atom.payload)),
            _ => {}
        }
    }
    if let Some(note) = note
        && !built.fragmented
    {
        apply_gapless(&mut built.tracks, note);
    }
    let movie = built.matrix;
    for track in &mut built.tracks {
        let combined = combine(track.matrix, movie).unwrap_or([0; 9]);
        track.stream.display = display_quarter(combined);
    }
    if built.timescale == 0 {
        return Err(Error::Unsupported {
            what: "movie timescale 0",
        });
    }
    Ok(built)
}

/// Give an `iTunSMPB` note to the movie's one sound track, when that is AAC,
/// has no edit list, and its samples add up to the note's counts. A
/// fragmented movie's samples are not all in `moov`, so it takes none.
///
/// The note names no track. FFmpeg gives it to the last track read and skips
/// the priming for AAC alone; an edit list, when the track has one, is what
/// places its samples.
fn apply_gapless(tracks: &mut [BuiltTrack], note: Gapless) {
    let mut sound = tracks
        .iter_mut()
        .filter(|track| matches!(track.stream.params.kind, MediaKind::Audio(_)));
    let (Some(track), None) = (sound.next(), sound.next()) else {
        return;
    };
    let params = &track.stream.params;
    if params.codec != CodecId::Aac || !track.stream.edits.is_empty() {
        return;
    }
    track.stream.gapless = note.fitting(params.duration_ticks);
}

fn parse_mvhd(payload: &[u8], built: &mut Built) -> Result<(), Error> {
    let mut reader = Reader::new(payload, 0);
    let version = reader.u8()?;
    reader.skip(3)?;
    if version == 0 {
        built.created = u64::from(reader.u32()?);
        reader.skip(4)?;
        built.timescale = reader.u32()?;
        built.duration = u64::from(reader.u32()?);
    } else {
        built.created = reader.u64()?;
        reader.skip(8)?;
        built.timescale = reader.u32()?;
        built.duration = reader.u64()?;
    }
    if reader.remaining().len() >= 52 {
        reader.skip(16)?;
        built.matrix = read_matrix(&mut reader)?;
    }
    if built.timescale == 0 {
        return Err(Error::Unsupported {
            what: "movie timescale 0",
        });
    }
    Ok(())
}

fn parse_mvex(
    payload: &[u8],
    built: &mut Built,
    budget: &mut u32,
    depth: u32,
) -> Result<(), Error> {
    let _depth = parse::enter(depth)?;
    for atom in parse::atoms(payload, 0, budget)? {
        if atom.kind != *b"trex" {
            continue;
        }
        let mut reader = Reader::new(atom.payload, 0);
        reader.skip(4)?;
        let track_id = reader.u32()?;
        reader.skip(4)?;
        let row = Trex {
            duration: reader.u32()?,
            size: reader.u32()?,
            flags: reader.u32()?,
        };
        built.trex.entry(track_id).or_insert(row);
    }
    Ok(())
}

fn parse_trak(
    payload: &[u8],
    allowance: &mut Allowance,
    budget: &mut u32,
    depth: u32,
) -> Result<(BuiltTrack, Option<Grouped>), Error> {
    let depth = parse::enter(depth)?;
    let mut draft = Draft {
        id: 0,
        timescale: 0,
        language: *b"und",
        handler: *b"none",
        duration: 0,
        width: 0,
        height: 0,
        entries: Vec::new(),
        stts: Vec::new(),
        ctts: Vec::new(),
        stsc: Vec::new(),
        sizes: Sizes::Constant { size: 0, count: 0 },
        chunks: Vec::new(),
        sync: Sync::All,
        partial_sync: Vec::new(),
        edits: Vec::new(),
        refs_in_file: Vec::new(),
        matrix: IDENTITY,
    };
    for atom in parse::atoms(payload, 0, budget)? {
        match &atom.kind {
            b"tkhd" => parse_tkhd(atom.payload, &mut draft)?,
            b"edts" => parse_edts(atom.payload, &mut draft, budget, depth)?,
            b"mdia" => parse_mdia(atom.payload, &mut draft, budget, depth)?,
            _ => {}
        }
    }
    if draft.timescale == 0 {
        return Err(Error::Unsupported {
            what: "media timescale 0",
        });
    }
    let entry = draft.entries.first();
    let (codec, kind, extradata, color, sample_entry, data_ref, framing) = match entry {
        Some(desc) => (
            desc.codec,
            fit_kind(desc.kind, draft.width, draft.height, draft.timescale),
            desc.extradata.clone(),
            desc.color,
            desc.fourcc,
            desc.data_reference,
            desc.framing,
        ),
        None => {
            return Err(Error::Missing {
                what: "sample description",
            });
        }
    };
    let self_contained = data_ref == 0
        || draft.refs_in_file.is_empty()
        || draft
            .refs_in_file
            .get(usize::from(data_ref.saturating_sub(1)))
            .copied()
            .unwrap_or(false);
    let tables = Tables {
        stts: draft.stts,
        ctts: draft.ctts,
        stsc: draft.stsc,
        sizes: draft.sizes,
        chunks: draft.chunks,
        sync: draft.sync,
        partial_sync: draft.partial_sync,
    };
    let no_sync = index::no_sync_samples(&tables.sync, &tables.partial_sync);
    let kind = match (kind, &tables.sizes) {
        (MediaKind::Audio(audio), Sizes::Constant { size, .. }) if sample_entry == *b"ipcm" => {
            MediaKind::Audio(fit_integer_pcm(audio, *size))
        }
        (kind, _) => kind,
    };
    let mut grouped = None;
    // A movie with a track in another file is refused whole.
    let samples = if tables.sizes.count() == 0 || !self_contained {
        Vec::new()
    } else if matches!(kind, MediaKind::Audio(_)) && index::groupable(&tables) {
        // One table sample is one audio frame. The entry's frame size wins
        // over `stsz`, where classic QuickTime writes 1.
        let stated = match tables.sizes {
            Sizes::Constant { size, .. } => size,
            Sizes::Table(_) => 0,
        };
        let framing = framing.unwrap_or(Framing {
            frames: 1,
            bytes: stated,
        });
        grouped = Some(index::group(&tables, framing)?);
        Vec::new()
    } else {
        index::build(&tables, allowance)?
    };
    let duration_ticks = match &grouped {
        Some(grouped) => grouped.frames(),
        None => samples.iter().fold(0u64, |sum, sample| {
            sum.saturating_add(u64::from(sample.duration))
        }),
    };
    // An empty `stss` speaks of the table's own samples. A table with none,
    // as a fragmented file's `moov` has, says nothing of the fragments,
    // which flag their keyframes themselves.
    let no_sync = no_sync && grouped.is_none() && !samples.is_empty();
    let track = BuiltTrack {
        stream: Stream {
            params: StreamParams {
                track_id: draft.id,
                codec,
                kind,
                timescale: Timescale(draft.timescale),
                language: draft.language,
                extradata,
                duration_ticks: if duration_ticks == 0 {
                    draft.duration
                } else {
                    duration_ticks
                },
                sample_entry,
                color,
            },
            edits: draft.edits,
            gapless: None,
            display: DisplayQuarter::Zero,
        },
        matrix: draft.matrix,
        no_sync,
        samples,
        self_contained,
    };
    Ok((track, grouped))
}

fn fit_kind(kind: MediaKind, tkhd_width: u32, tkhd_height: u32, timescale: u32) -> MediaKind {
    match kind {
        // Neither the entry nor the codec configuration gave a rate. The
        // media timescale of an audio track is its rate, as FFmpeg takes it.
        MediaKind::Audio(audio) if audio.sample_rate == 0 && timescale > 1 => {
            MediaKind::Audio(AudioParams {
                sample_rate: timescale,
                ..audio
            })
        }
        MediaKind::Video(video) if video.width == 0 && video.height == 0 => {
            MediaKind::Video(VideoParams {
                width: tkhd_width,
                height: tkhd_height,
            })
        }
        other => other,
    }
}

/// An `ipcm` track whose `stsz` frame size disagrees with its `pcmC`
/// sample size takes the width from `stsz`. FFmpeg 6.1 wrote 24-bit PCM
/// with a `pcmC` that says 32 bits; the bytes in the file are 24-bit.
fn fit_integer_pcm(audio: AudioParams, frame_bytes: u32) -> AudioParams {
    use crate::legacy::SampleFormat as F;
    let channels = u32::from(audio.channels);
    if channels == 0 || !frame_bytes.is_multiple_of(channels) {
        return audio;
    }
    let little = matches!(audio.format, F::S16Le | F::S24Le | F::S32Le);
    let big = matches!(audio.format, F::S16Be | F::S24Be | F::S32Be);
    if !little && !big {
        return audio;
    }
    let (format, bits) = match (frame_bytes / channels, little) {
        (2, true) => (F::S16Le, 16),
        (2, false) => (F::S16Be, 16),
        (3, true) => (F::S24Le, 24),
        (3, false) => (F::S24Be, 24),
        (4, true) => (F::S32Le, 32),
        (4, false) => (F::S32Be, 32),
        _ => return audio,
    };
    AudioParams {
        format,
        bits_per_sample: bits,
        ..audio
    }
}

fn parse_tkhd(payload: &[u8], draft: &mut Draft) -> Result<(), Error> {
    let mut reader = Reader::new(payload, 0);
    let version = reader.u8()?;
    reader.skip(3)?;
    if version == 0 {
        reader.skip(8)?;
        draft.id = reader.u32()?;
        reader.skip(4)?;
        let _duration = reader.u32()?;
    } else {
        reader.skip(16)?;
        draft.id = reader.u32()?;
        reader.skip(4)?;
        let _duration = reader.u64()?;
    }
    read_track_geometry(&mut reader, draft)
}

fn read_track_geometry(reader: &mut Reader<'_>, draft: &mut Draft) -> Result<(), Error> {
    reader.skip(16)?;
    draft.matrix = read_matrix(reader)?;
    let width = reader.u32()?;
    let height = reader.u32()?;
    draft.width = width >> 16;
    draft.height = height >> 16;
    Ok(())
}

fn read_matrix(reader: &mut Reader<'_>) -> Result<[i32; 9], Error> {
    let mut matrix = [0; 9];
    for cell in &mut matrix {
        *cell = reader.i32()?;
    }
    Ok(matrix)
}

/// `track` times `movie`, in the file's fixed-point layout.
///
/// The first two columns are 16.16 and the last column is 2.30. A product
/// that does not fit in `i32` is refused.
fn combine(track: [i32; 9], movie: [i32; 9]) -> Option<[i32; 9]> {
    let shift = [16, 16, 30];
    let mut out = [0; 9];
    for row in 0..3 {
        for col in 0..3 {
            let mut sum = 0_i64;
            for k in 0..3 {
                let product =
                    i64::from(track[row * 3 + k]).checked_mul(i64::from(movie[k * 3 + col]))?;
                sum = sum.checked_add(product >> shift[k])?;
            }
            out[row * 3 + col] = i32::try_from(sum).ok()?;
        }
    }
    Some(out)
}

fn display_quarter(matrix: [i32; 9]) -> DisplayQuarter {
    let (a, b, c, d) = (matrix[0], matrix[1], matrix[3], matrix[4]);
    if a == FIXED_ONE && b == 0 && c == 0 && d == FIXED_ONE {
        DisplayQuarter::Zero
    } else if a == 0 && b == FIXED_ONE && c == -FIXED_ONE && d == 0 {
        DisplayQuarter::Clockwise90
    } else if a == -FIXED_ONE && b == 0 && c == 0 && d == -FIXED_ONE {
        DisplayQuarter::Half
    } else if a == 0 && b == -FIXED_ONE && c == FIXED_ONE && d == 0 {
        DisplayQuarter::Clockwise270
    } else {
        DisplayQuarter::Zero
    }
}

fn parse_edts(
    payload: &[u8],
    draft: &mut Draft,
    budget: &mut u32,
    depth: u32,
) -> Result<(), Error> {
    let _depth = parse::enter(depth)?;
    for atom in parse::atoms(payload, 0, budget)? {
        if atom.kind == *b"elst" {
            parse_elst(atom.payload, draft)?;
        }
    }
    Ok(())
}

fn parse_elst(payload: &[u8], draft: &mut Draft) -> Result<(), Error> {
    let mut reader = Reader::new(payload, 0);
    let version = reader.u8()?;
    reader.skip(3)?;
    let count = reader.u32()?;
    // A track may split its list over several boxes. The limit is for them all.
    let held = u64::try_from(draft.edits.len()).unwrap_or(u64::MAX);
    let total = held.saturating_add(u64::from(count));
    if total > u64::try_from(MAX_EDITS).unwrap_or(0) {
        return Err(Error::Limit {
            what: "edits",
            value: total,
        });
    }
    for _ in 0..count {
        let (duration, media_time) = if version == 0 {
            let duration = u64::from(reader.u32()?);
            let media = reader.i32()?;
            (duration, i64::from(media))
        } else {
            (reader.u64()?, reader.i64()?)
        };
        let media_rate = reader.u32()?;
        draft.edits.push(Edit {
            segment_duration: duration,
            media_time: if media_time == -1 {
                None
            } else {
                Some(media_time)
            },
            media_rate,
        });
    }
    Ok(())
}

fn parse_mdia(
    payload: &[u8],
    draft: &mut Draft,
    budget: &mut u32,
    depth: u32,
) -> Result<(), Error> {
    let depth = parse::enter(depth)?;
    for atom in parse::atoms(payload, 0, budget)? {
        match &atom.kind {
            b"mdhd" => parse_mdhd(atom.payload, draft)?,
            b"hdlr" => parse_hdlr(atom.payload, draft)?,
            b"minf" => parse_minf(atom.payload, draft, budget, depth)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_mdhd(payload: &[u8], draft: &mut Draft) -> Result<(), Error> {
    let mut reader = Reader::new(payload, 0);
    let version = reader.u8()?;
    reader.skip(3)?;
    if version == 0 {
        reader.skip(8)?;
        draft.timescale = reader.u32()?;
        draft.duration = u64::from(reader.u32()?);
    } else {
        reader.skip(16)?;
        draft.timescale = reader.u32()?;
        draft.duration = reader.u64()?;
    }
    let language = reader.u16()?;
    draft.language = unpack_language(language);
    if draft.timescale == 0 {
        return Err(Error::Unsupported {
            what: "media timescale 0",
        });
    }
    Ok(())
}

fn parse_hdlr(payload: &[u8], draft: &mut Draft) -> Result<(), Error> {
    let mut reader = Reader::new(payload, 0);
    reader.skip(4)?;
    reader.skip(4)?;
    let mut kind = [0u8; 4];
    kind.copy_from_slice(reader.take(4)?);
    draft.handler = kind;
    Ok(())
}

fn parse_minf(
    payload: &[u8],
    draft: &mut Draft,
    budget: &mut u32,
    depth: u32,
) -> Result<(), Error> {
    let depth = parse::enter(depth)?;
    for atom in parse::atoms(payload, 0, budget)? {
        match &atom.kind {
            b"dinf" => parse_dinf(atom.payload, draft, budget, depth)?,
            b"stbl" => parse_stbl(atom.payload, draft, budget, depth)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_dinf(
    payload: &[u8],
    draft: &mut Draft,
    budget: &mut u32,
    depth: u32,
) -> Result<(), Error> {
    let _depth = parse::enter(depth)?;
    for atom in parse::atoms(payload, 0, budget)? {
        if atom.kind == *b"dref" {
            parse_dref(atom.payload, draft, budget)?;
        }
    }
    Ok(())
}

fn parse_dref(payload: &[u8], draft: &mut Draft, budget: &mut u32) -> Result<(), Error> {
    let mut reader = Reader::new(payload, 0);
    reader.skip(4)?;
    let _count = reader.u32()?;
    for atom in parse::atoms(reader.remaining(), 0, budget)? {
        if atom.payload.len() < 4 {
            return Err(Error::Truncated { at: 0, needed: 4 });
        }
        let flags = u32::from_be_bytes([0, atom.payload[1], atom.payload[2], atom.payload[3]]);
        draft.refs_in_file.push(flags & 1 == 1);
    }
    Ok(())
}

fn parse_stbl(
    payload: &[u8],
    draft: &mut Draft,
    budget: &mut u32,
    depth: u32,
) -> Result<(), Error> {
    let depth = parse::enter(depth)?;
    for atom in parse::atoms(payload, 0, budget)? {
        match &atom.kind {
            b"stsd" => {
                draft.entries = stsd::parse_stsd(atom.payload, draft.handler, budget, depth)?;
            }
            b"stts" => draft.stts = parse_stts(atom.payload)?,
            b"ctts" => draft.ctts = parse_ctts(atom.payload)?,
            b"stsc" => draft.stsc = parse_stsc(atom.payload)?,
            b"stsz" => draft.sizes = parse_stsz(atom.payload)?,
            b"stz2" => draft.sizes = parse_stz2(atom.payload)?,
            b"stco" => draft.chunks = parse_offsets(atom.payload, false)?,
            b"co64" => draft.chunks = parse_offsets(atom.payload, true)?,
            b"stss" => draft.sync = Sync::Only(parse_sync_numbers(atom.payload)?),
            b"stps" => draft.partial_sync = parse_sync_numbers(atom.payload)?,
            _ => {}
        }
    }
    Ok(())
}

fn parse_stts(payload: &[u8]) -> Result<Vec<Run>, Error> {
    let mut reader = Reader::new(payload, 0);
    reader.skip(4)?;
    let count = reader.u32()?;
    check_rows(count)?;
    let mut rows = Vec::new();
    for _ in 0..count {
        rows.push(Run {
            count: reader.u32()?,
            delta: reader.u32()?,
        });
    }
    Ok(rows)
}

fn parse_ctts(payload: &[u8]) -> Result<Vec<CtsRun>, Error> {
    let mut reader = Reader::new(payload, 0);
    let version = reader.u8()?;
    reader.skip(3)?;
    let count = reader.u32()?;
    check_rows(count)?;
    let mut rows = Vec::new();
    for _ in 0..count {
        let samples = reader.u32()?;
        // The 2022 text makes version 0 unsigned. QuickTime stores a negative
        // offset in that field, and the high bit is the sign. Versions 0 and 1
        // are read as a signed 32-bit value so those files can be rewritten.
        // A positive offset at or above 2^31 is not represented.
        if version > 1 {
            return Err(Error::Unsupported {
                what: "composition offset version",
            });
        }
        let offset = i64::from(reader.i32()?);
        if samples > 0 {
            rows.push(CtsRun {
                count: samples,
                offset,
            });
        }
    }
    Ok(rows)
}

fn parse_stsc(payload: &[u8]) -> Result<Vec<ChunkMap>, Error> {
    let mut reader = Reader::new(payload, 0);
    reader.skip(4)?;
    let count = reader.u32()?;
    check_rows(count)?;
    let mut rows = Vec::new();
    for _ in 0..count {
        rows.push(ChunkMap {
            first_chunk: reader.u32()?,
            samples_per_chunk: reader.u32()?,
        });
        let _description = reader.u32()?;
    }
    Ok(rows)
}

fn parse_stsz(payload: &[u8]) -> Result<Sizes, Error> {
    let mut reader = Reader::new(payload, 0);
    reader.skip(4)?;
    let sample_size = reader.u32()?;
    let count = reader.u32()?;
    if sample_size != 0 {
        // No row is stored for a constant size. `index::build` bounds the
        // count when it makes a row per sample; grouped audio makes none.
        return Ok(Sizes::Constant {
            size: sample_size,
            count: u64::from(count),
        });
    }
    if u64::from(count) > MAX_SAMPLES {
        return Err(Error::Limit {
            what: "samples",
            value: u64::from(count),
        });
    }
    let mut rows = Vec::new();
    for _ in 0..count {
        rows.push(reader.u32()?);
    }
    Ok(Sizes::Table(rows))
}

fn parse_stz2(payload: &[u8]) -> Result<Sizes, Error> {
    let mut reader = Reader::new(payload, 0);
    reader.skip(4)?;
    reader.skip(3)?;
    let field = reader.u8()?;
    let count = reader.u32()?;
    if u64::from(count) > MAX_SAMPLES {
        return Err(Error::Limit {
            what: "samples",
            value: u64::from(count),
        });
    }
    if !matches!(field, 4 | 8 | 16) {
        return Err(Error::Unsupported {
            what: "sample size field",
        });
    }
    let mut rows = Vec::new();
    if field == 4 {
        let mut pending: Option<u8> = None;
        for _ in 0..count {
            let nibble = match pending.take() {
                Some(low) => low,
                None => {
                    let byte = reader.u8()?;
                    pending = Some(byte & 0x0f);
                    byte >> 4
                }
            };
            rows.push(u32::from(nibble));
        }
    } else if field == 8 {
        for _ in 0..count {
            rows.push(u32::from(reader.u8()?));
        }
    } else {
        for _ in 0..count {
            rows.push(u32::from(reader.u16()?));
        }
    }
    Ok(Sizes::Table(rows))
}

fn parse_offsets(payload: &[u8], wide: bool) -> Result<Vec<u64>, Error> {
    let mut reader = Reader::new(payload, 0);
    reader.skip(4)?;
    let count = reader.u32()?;
    check_rows(count)?;
    let mut rows = Vec::new();
    for _ in 0..count {
        rows.push(if wide {
            reader.u64()?
        } else {
            u64::from(reader.u32()?)
        });
    }
    Ok(rows)
}

fn parse_sync_numbers(payload: &[u8]) -> Result<Vec<u32>, Error> {
    let mut reader = Reader::new(payload, 0);
    reader.skip(4)?;
    let count = reader.u32()?;
    check_rows(count)?;
    let mut rows = Vec::new();
    for _ in 0..count {
        let number = reader.u32()?;
        if let Some(index) = number.checked_sub(1) {
            rows.push(index);
        }
    }
    rows.sort_unstable();
    rows.dedup();
    Ok(rows)
}

fn check_rows(count: u32) -> Result<(), Error> {
    if usize::try_from(count).unwrap_or(usize::MAX) > MAX_TABLE_ROWS {
        Err(Error::Limit {
            what: "table rows",
            value: u64::from(count),
        })
    } else {
        Ok(())
    }
}

fn unpack_language(packed: u16) -> [u8; 3] {
    let byte = |shift: u16| -> u8 {
        let value = u8::try_from((packed >> shift) & 0x1f).unwrap_or(0);
        value.saturating_add(0x60)
    };
    [byte(10), byte(5), byte(0)]
}

#[must_use]
pub fn pack_language(language: [u8; 3]) -> u16 {
    let piece = |byte: u8| -> u16 { u16::from(byte.saturating_sub(0x60) & 0x1f) };
    (piece(language[0]) << 10) | (piece(language[1]) << 5) | piece(language[2])
}
