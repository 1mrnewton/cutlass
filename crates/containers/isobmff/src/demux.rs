//! Open, read, and seek. Packet timestamps stay in the track timescale.
//! An edit list is exposed on the stream and is not applied to those timestamps.

use crate::brand::{self, parse_ftyp};
use crate::clock;
use crate::fragment::{self, RunAllowance, SidxRef, Tfra};
use crate::heif;
use crate::index::{Allowance, Grouped, Samples};
use crate::legacy::{Demux, Error, Packet, SeekAt, Source, Stream, Timescale};
use crate::limits::{MAX_ATOMS, MAX_FILE_SAMPLES, MAX_METADATA_BYTES, MAX_SAMPLES, MAX_TABLE_ROWS};
use crate::movie::{self, BuiltTrack, Trex};
use crate::parse::{self, FileHeader, file_header};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

struct Runtime {
    samples: Samples,
    cursor: usize,
    no_sync: bool,
    next_dts: i64,
    timescale: u32,
}

struct Fragments {
    first: u64,
    next: u64,
    trex: BTreeMap<u32, Trex>,
    sidx: Vec<SidxRef>,
    mfra: Option<Vec<Tfra>>,
    /// Built by walking every `moof` when the file has neither `sidx` nor `mfra`.
    walked: Option<Vec<Tfra>>,
    exhausted: bool,
    /// Boxes passed since the last packet or seek.
    passed: u32,
    /// What the runs without rows may still claim, reading on from a seek.
    allowance: RunAllowance,
}

/// Where the file keeps sample bytes: the payloads of `mdat` and `idat`, by
/// their first byte. Top-level boxes do not overlap, so the last range that
/// starts at or before an offset is the only one that can hold it.
#[derive(Default)]
struct Media {
    ranges: BTreeMap<u64, u64>,
}

impl Media {
    /// Keep the range of `header`'s payload. An empty one holds no sample.
    fn add(&mut self, header: &FileHeader) {
        if header.end > header.payload_start && !self.holds(header.payload_start, header.end) {
            self.ranges.insert(header.payload_start, header.end);
        }
    }

    fn holds(&self, start: u64, end: u64) -> bool {
        self.ranges
            .range(..=start)
            .next_back()
            .is_some_and(|(_, stop)| end <= *stop)
    }

    /// Whether a sample's bytes are media. A sample of no bytes reads none.
    fn contains(&self, offset: u64, size: u32) -> bool {
        size == 0
            || offset
                .checked_add(u64::from(size))
                .is_some_and(|end| self.holds(offset, end))
    }
}

/// A demuxer for MP4, QuickTime, M4A, M4V, 3GP, fragmented MP4, HEIC, and AVIF.
pub struct IsoBmff {
    movie_timescale: Timescale,
    /// `mvhd`'s creation time as it is stored. 0 is absent.
    created: u64,
    brands: Vec<[u8; 4]>,
    streams: Vec<Stream>,
    tracks: Vec<Runtime>,
    media: Media,
    fragments: Option<Fragments>,
    file_len: u64,
    index_entries_visited: u32,
}

impl IsoBmff {
    #[must_use]
    pub fn brands(&self) -> &[[u8; 4]] {
        &self.brands
    }

    pub fn open(source: &mut dyn Source) -> Result<Self, Error> {
        let file_len = source.len();
        if file_len < 8 {
            return Err(Error::Truncated { at: 0, needed: 8 });
        }
        let mut kind_buf = [0u8; 8];
        source.read_exact_at(0, &mut kind_buf)?;
        let kind = [kind_buf[4], kind_buf[5], kind_buf[6], kind_buf[7]];
        if kind != *b"ftyp" && !brand::headerless_quicktime(&kind) {
            return Err(Error::NotThisFamily);
        }
        let mut at = 0u64;
        let mut budget = 0u32;
        let mut allowance = Allowance::new(file_len);
        let mut brands = Vec::new();
        let mut saw_ftyp = false;
        let mut movie = None;
        let mut first_moof = None;
        let mut sidx = Vec::new();
        let mut media = Media::default();
        let mut meta: Option<(u64, Vec<u8>)> = None;
        let mut headerless = false;

        while at < file_len {
            let Some(header) = file_header(source, at, file_len)? else {
                break;
            };
            parse::count_box(&mut budget)?;
            match &header.kind {
                b"ftyp" => {
                    let payload = parse::load_payload(source, &header, MAX_METADATA_BYTES)?;
                    let parsed = parse_ftyp(&payload)?;
                    brands.push(parsed.major);
                    brands.extend(parsed.compatible);
                    saw_ftyp = true;
                }
                b"moov" => {
                    let payload = parse::load_payload(source, &header, MAX_METADATA_BYTES)?;
                    // The last movie counts, so the one before it is let go first.
                    drop(movie.take());
                    let built = movie::parse_moov(&payload, &mut allowance, &mut budget, 0)?;
                    movie = Some(built);
                }
                b"moof" if movie.is_some() => {
                    first_moof = Some(header.start);
                    break;
                }
                b"sidx" => {
                    let payload = parse::load_payload(source, &header, MAX_METADATA_BYTES)?;
                    sidx.extend(fragment::parse_sidx(&payload, header.end)?);
                    if sidx.len() > MAX_TABLE_ROWS {
                        return Err(Error::Limit {
                            what: "table rows",
                            value: u64::try_from(sidx.len()).unwrap_or(u64::MAX),
                        });
                    }
                }
                b"meta" => {
                    let payload = parse::load_payload(source, &header, MAX_METADATA_BYTES)?;
                    meta = Some((header.payload_start, payload));
                }
                b"mdat" | b"idat" => media.add(&header),
                kind if brand::headerless_quicktime(kind) => headerless = true,
                _ => {}
            }
            at = header.end;
        }

        if !saw_ftyp && movie.is_none() && meta.is_none() && !headerless {
            return Err(Error::NotThisFamily);
        }

        if let Some(built) = movie {
            if built.tracks.iter().any(|track| !track.self_contained) {
                return Err(Error::ExternalReference);
            }
            distinct_tracks(&built.tracks)?;
            let fragments = if built.fragmented {
                Some(Fragments {
                    first: first_moof.unwrap_or(at),
                    next: first_moof.unwrap_or(at),
                    trex: built.trex,
                    sidx,
                    mfra: None,
                    walked: None,
                    exhausted: first_moof.is_none(),
                    passed: 0,
                    allowance: RunAllowance::new(file_len),
                })
            } else {
                None
            };
            let mut opened = from_tracks(
                Timescale(built.timescale),
                brands,
                built.tracks,
                built.grouped,
                media,
                fragments,
                file_len,
            );
            opened.created = built.created;
            // A finished fragment movie often leaves `mvhd` and `mdhd` at zero.
            // The sample time lives in the fragments.
            if opened.fragments.is_some()
                && opened
                    .streams
                    .iter()
                    .any(|stream| stream.params.duration_ticks == 0)
            {
                opened.measure_fragments(source)?;
            }
            return Ok(opened);
        }

        if let Some((origin, payload)) = meta {
            let tracks = heif::parse_meta(&payload, origin, &mut budget, 0)?;
            if !tracks.is_empty() {
                distinct_tracks(&tracks)?;
                return Ok(from_tracks(
                    Timescale(1),
                    brands,
                    tracks,
                    Vec::new(),
                    media,
                    None,
                    file_len,
                ));
            }
        }

        Err(Error::Missing { what: "moov" })
    }
}

fn restore_fragment_cursor(fragments: &mut Option<Fragments>, saved: Option<(u64, bool)>) {
    let Some((next, exhausted)) = saved else {
        return;
    };
    if let Some(fragments) = fragments {
        fragments.next = next;
        fragments.exhausted = exhausted;
    }
}

/// Packets and seeks name a track by its id, so two tracks cannot share one.
/// There are at most [`crate::limits::MAX_TRACKS`].
fn distinct_tracks(tracks: &[BuiltTrack]) -> Result<(), Error> {
    for (index, track) in tracks.iter().enumerate() {
        let id = track.stream.params.track_id;
        if tracks
            .iter()
            .take(index)
            .any(|earlier| earlier.stream.params.track_id == id)
        {
            return Err(Error::DuplicateTrack { id });
        }
    }
    Ok(())
}

fn from_tracks(
    movie_timescale: Timescale,
    brands: Vec<[u8; 4]>,
    built: Vec<BuiltTrack>,
    grouped: Vec<Option<Grouped>>,
    media: Media,
    fragments: Option<Fragments>,
    file_len: u64,
) -> IsoBmff {
    let mut streams = Vec::new();
    let mut tracks = Vec::new();
    let mut grouped = grouped.into_iter();
    for track in built {
        let timescale = track.stream.params.timescale.get();
        let samples = match grouped.next().flatten() {
            Some(grouped) => Samples::Grouped(grouped),
            None => Samples::Table(track.samples),
        };
        let next_dts = samples
            .last()
            .map(|sample| sample.dts.saturating_add(i64::from(sample.duration)))
            .unwrap_or(0);
        streams.push(track.stream);
        tracks.push(Runtime {
            samples,
            cursor: 0,
            no_sync: track.no_sync,
            next_dts,
            timescale,
        });
    }
    IsoBmff {
        movie_timescale,
        created: 0,
        brands,
        streams,
        tracks,
        media,
        fragments,
        file_len,
        index_entries_visited: 0,
    }
}

impl Demux for IsoBmff {
    fn movie_timescale(&self) -> Timescale {
        self.movie_timescale
    }

    fn streams(&self) -> &[Stream] {
        &self.streams
    }

    fn read_packet(&mut self, source: &mut dyn Source) -> Result<Option<Packet>, Error> {
        if let Some(fragments) = &mut self.fragments {
            fragments.passed = 0;
        }
        loop {
            if let Some((track_index, sample_index)) = self.next_loaded() {
                return self.emit(source, track_index, sample_index);
            }
            if self.fragments.is_some() && !self.fragment_done() {
                if !self.load_fragment(source, false)? {
                    return Ok(None);
                }
                continue;
            }
            return Ok(None);
        }
    }

    fn seek(
        &mut self,
        source: &mut dyn Source,
        track_id: u32,
        ticks: i64,
    ) -> Result<SeekAt, Error> {
        let Some(index) = self
            .streams
            .iter()
            .position(|stream| stream.params.track_id == track_id)
        else {
            return Err(Error::Missing { what: "track" });
        };
        if self.tracks.get(index).is_some_and(|track| track.no_sync) {
            return Err(Error::SeekLimited {
                reason: "track has no sync samples",
            });
        }
        if self.fragments.is_some() && !self.span_contains(index, ticks) {
            if let Some(fragments) = &mut self.fragments {
                fragments.passed = 0;
                fragments.allowance = RunAllowance::new(self.file_len);
            }
            let saved = self.snapshot();
            if let Err(err) = self.land_fragment(source, index, ticks) {
                self.restore(saved);
                return Err(err);
            }
        }
        self.place(index, ticks)
    }
}

/// An opened ISO base media file that owns its reader.
///
/// [`IsoBmff`] still takes a source on each read. This type is the shared
/// demux: one owner, one access unit per call, timestamps in the track timescale.
pub struct IsoBmffFile<R> {
    movie: IsoBmff,
    source: crate::shared::RandomSource<R>,
    shared: Vec<cutlass_container::Stream>,
    cancelled: bool,
}

impl<R: Read + Seek> IsoBmffFile<R> {
    /// Reads the file header and publishes streams only after that succeeds.
    pub fn open(mut reader: R) -> Result<Self, cutlass_container::OpenError> {
        let length = reader.seek(SeekFrom::End(0)).map_err(|error| {
            cutlass_container::OpenError::Source {
                message: error.to_string(),
            }
        })?;
        reader
            .seek(SeekFrom::Start(0))
            .map_err(|error| cutlass_container::OpenError::Source {
                message: error.to_string(),
            })?;
        let mut source = crate::shared::RandomSource::new(
            cutlass_container::Input::random(reader, length, cutlass_container::Limits::standard()),
            length,
        );
        let movie = IsoBmff::open(&mut source).map_err(crate::shared::map_open)?;
        let shared = crate::shared::map_streams(movie.movie_timescale.get(), &movie.streams)?;
        Ok(Self {
            movie,
            source,
            shared,
            cancelled: false,
        })
    }
}

impl<R: Read + Seek + Send> cutlass_container::Demux for IsoBmffFile<R> {
    fn family(&self) -> cutlass_codec::ContainerId {
        cutlass_codec::ContainerId::Isobmff
    }

    fn streams(&self) -> &[cutlass_container::Stream] {
        &self.shared
    }

    fn gaps(&self) -> &[cutlass_container::Gap] {
        &[]
    }

    fn indexed_end(&self, track: cutlass_container::TrackId) -> Option<i64> {
        self.movie.indexed_end(track.get())
    }

    fn read_packet(
        &mut self,
    ) -> Result<Option<cutlass_codec::Packet>, cutlass_container::ReadError> {
        if self.cancelled {
            return Err(cutlass_container::ReadError::Cancelled);
        }
        match Demux::read_packet(&mut self.movie, &mut self.source) {
            Ok(Some(packet)) => Ok(Some(crate::shared::to_shared(packet)?)),
            Ok(None) => Ok(None),
            Err(error) => Err(crate::shared::map_read(error)),
        }
    }

    fn seek(
        &mut self,
        to: cutlass_container::SeekTo,
    ) -> Result<cutlass_container::SeekLanding, cutlass_container::ReadError> {
        if self.cancelled {
            return Err(cutlass_container::ReadError::Cancelled);
        }
        let Some(index) = self
            .movie
            .streams
            .iter()
            .position(|stream| stream.params.track_id == to.track)
        else {
            return Err(cutlass_container::ReadError::Seek(
                cutlass_container::SeekError::UnknownTrack,
            ));
        };
        let track_end = self.movie.tracks.get(index).and_then(|track| {
            track
                .samples
                .last()
                .map(|sample| sample.dts.saturating_add(i64::from(sample.duration)))
        });
        let time = if to.end.is_some_and(|end| to.time >= end) {
            track_end.unwrap_or(to.time)
        } else {
            to.time
        };
        let at = Demux::seek(&mut self.movie, &mut self.source, to.track, time)
            .map_err(crate::shared::map_read)?;
        let cursor = self
            .movie
            .tracks
            .get(index)
            .map(|track| track.cursor)
            .unwrap_or(0);
        let sample = self
            .movie
            .tracks
            .get(index)
            .and_then(|track| track.samples.get(cursor));
        let Some(sample) = sample else {
            return Ok(cutlass_container::SeekLanding {
                landing: cutlass_container::Landing::End,
                index_used: at.used_index,
                payload_scans: 0,
                entries_visited: self.movie.index_entries_visited,
            });
        };
        let ordinal = u32::try_from(cursor).map_err(|_| cutlass_container::ReadError::Source {
            message: "sample index does not fit".to_owned(),
        })?;
        Ok(cutlass_container::SeekLanding {
            landing: cutlass_container::Landing::Packet {
                ordinal,
                time: sample.pts,
                keyframe: sample.keyframe,
                preroll: at.preroll,
                byte_position: sample.offset,
            },
            index_used: at.used_index,
            payload_scans: 0,
            entries_visited: self.movie.index_entries_visited,
        })
    }

    fn cancel(&mut self) {
        self.cancelled = true;
    }

    fn consumed(&self) -> u64 {
        self.source.consumed()
    }

    fn clock(&mut self) -> Result<cutlass_container::FileClock, cutlass_container::ReadError> {
        if self.cancelled {
            return Err(cutlass_container::ReadError::Cancelled);
        }
        self.movie
            .clock(&mut self.source)
            .map_err(crate::shared::map_read)
    }
}

impl IsoBmff {
    /// When the file says it was recorded: `mvhd`'s creation time and the
    /// first timecode track that states one.
    fn clock(&self, source: &mut dyn Source) -> Result<cutlass_container::FileClock, Error> {
        let mut timecode = None;
        for (stream, track) in self.streams.iter().zip(&self.tracks) {
            if timecode.is_some() || stream.params.sample_entry != clock::TIMECODE_ENTRY {
                continue;
            }
            let Some(counter) = clock::Counter::of(&stream.params) else {
                continue;
            };
            let origin = clock::origin(&stream.edits, self.movie_timescale, counter.timescale);
            let Some(sample) = (0..track.samples.len())
                .rev()
                .filter_map(|index| track.samples.get(index))
                .find(|sample| sample.dts <= origin.media)
                .or_else(|| track.samples.first())
            else {
                continue;
            };
            if sample.size < 4 || !self.media.contains(sample.offset, sample.size) {
                continue;
            }
            let mut frame = [0; 4];
            source.read_exact_at(sample.offset, &mut frame)?;
            timecode = counter.timecode(i32::from_be_bytes(frame), sample.dts, origin);
        }
        Ok(cutlass_container::FileClock {
            timecode,
            created: clock::unix_seconds(self.created),
        })
    }
}

impl IsoBmff {
    fn fragment_done(&self) -> bool {
        self.fragments
            .as_ref()
            .is_some_and(|fragments| fragments.exhausted)
    }

    fn next_loaded(&self) -> Option<(usize, usize)> {
        let mut best: Option<(usize, usize, u64)> = None;
        for (track_index, track) in self.tracks.iter().enumerate() {
            let Some(sample) = track.samples.get(track.cursor) else {
                continue;
            };
            let replace = best.is_none_or(|(_, _, offset)| sample.offset < offset);
            if replace {
                best = Some((track_index, track.cursor, sample.offset));
            }
        }
        best.map(|(track, sample, _)| (track, sample))
    }

    fn emit(
        &mut self,
        source: &mut dyn Source,
        track_index: usize,
        sample_index: usize,
    ) -> Result<Option<Packet>, Error> {
        let (sample, track_id, timescale) = {
            let Some(track) = self.tracks.get(track_index) else {
                return Err(Error::Missing { what: "track" });
            };
            let Some(sample) = track.samples.get(sample_index) else {
                return Err(Error::Missing { what: "sample" });
            };
            let Some(stream) = self.streams.get(track_index) else {
                return Err(Error::Missing { what: "track" });
            };
            (sample, stream.params.track_id, stream.params.timescale)
        };
        if !self.media.contains(sample.offset, sample.size) {
            return Err(Error::SampleExtendsPastMedia {
                offset: sample.offset,
                size: sample.size,
            });
        }
        let mut payload = vec![0u8; usize::try_from(sample.size).unwrap_or(0)];
        if payload.len() != usize::try_from(sample.size).unwrap_or(0) {
            return Err(Error::Limit {
                what: "packet",
                value: u64::from(sample.size),
            });
        }
        source.read_exact_at(sample.offset, &mut payload)?;
        if let Some(track) = self.tracks.get_mut(track_index) {
            track.cursor = sample_index.saturating_add(1);
        }
        Ok(Some(Packet {
            track_id,
            payload,
            dts: sample.dts,
            pts: sample.pts,
            duration: sample.duration,
            timescale,
            keyframe: sample.keyframe,
        }))
    }

    /// The latest `pts + duration` of track `track_id`'s samples, from the
    /// sample table. `None` for a fragmented file, whose later samples are
    /// not loaded at open, and for a track with no samples.
    fn indexed_end(&self, track_id: u32) -> Option<i64> {
        if self.fragments.is_some() {
            return None;
        }
        let index = self
            .streams
            .iter()
            .position(|stream| stream.params.track_id == track_id)?;
        self.tracks.get(index)?.samples.presentation_end()
    }

    fn span_contains(&self, index: usize, ticks: i64) -> bool {
        let Some(track) = self.tracks.get(index) else {
            return false;
        };
        let Some(first) = track.samples.first() else {
            return false;
        };
        let Some(last) = track.samples.last() else {
            return false;
        };
        let end = last.dts.saturating_add(i64::from(last.duration));
        ticks >= first.dts && ticks < end
    }

    fn place(&mut self, index: usize, ticks: i64) -> Result<SeekAt, Error> {
        let movie_scale = self.movie_timescale.get();
        let landing = locate(self.tracks.get(index).map(|track| &track.samples), ticks)?;
        let landing_dts = landing.dts;
        let landing_scale = self
            .tracks
            .get(index)
            .map(|track| track.timescale)
            .unwrap_or(1);
        let movie_time = scale_ticks(landing_dts, landing_scale, movie_scale);
        let mut cursors = Vec::new();
        for (track_index, track) in self.tracks.iter().enumerate() {
            if track_index == index {
                cursors.push(landing.cursor);
                continue;
            }
            let media_time = scale_ticks(movie_time, movie_scale, track.timescale);
            cursors.push(locate_any(&track.samples, media_time));
        }
        for (track, cursor) in self.tracks.iter_mut().zip(cursors) {
            track.cursor = cursor;
        }
        let Some(stream) = self.streams.get(index) else {
            return Err(Error::Missing { what: "track" });
        };
        self.index_entries_visited = landing.visited;
        Ok(SeekAt {
            track_id: stream.params.track_id,
            dts: landing.dts,
            keyframe: landing.keyframe,
            used_index: true,
            preroll: landing.preroll,
        })
    }

    fn seek_fragment(
        &mut self,
        source: &mut dyn Source,
        index: usize,
        ticks: i64,
    ) -> Result<(), Error> {
        let track_id = self
            .streams
            .get(index)
            .map(|stream| stream.params.track_id)
            .ok_or(Error::Missing { what: "track" })?;
        let offset = self.fragment_offset(source, track_id, ticks)?;
        let saved = self
            .fragments
            .as_ref()
            .map(|fragments| (fragments.next, fragments.exhausted));
        if let Some(fragments) = &mut self.fragments {
            fragments.next = offset;
            fragments.exhausted = false;
        }
        match self.load_fragment(source, false) {
            Ok(true) => Ok(()),
            Ok(false) => {
                restore_fragment_cursor(&mut self.fragments, saved);
                Err(Error::SeekLimited {
                    reason: "fragment index does not cover that time",
                })
            }
            Err(err) => {
                restore_fragment_cursor(&mut self.fragments, saved);
                Err(err)
            }
        }
    }

    fn fragment_offset(
        &mut self,
        source: &mut dyn Source,
        track_id: u32,
        ticks: i64,
    ) -> Result<u64, Error> {
        let time = u64::try_from(ticks.max(0)).unwrap_or(0);
        if let Some(hit) = self.fragments.as_ref().and_then(|fragments| {
            covering_offset(
                fragments.sidx.iter().filter(|row| row.track_id == track_id),
                time,
                |row| row.time,
                |row| row.offset,
            )
        }) {
            return Ok(hit);
        }
        self.ensure_mfra(source)?;
        if let Some(hit) = self.fragments.as_ref().and_then(|fragments| {
            fragments.mfra.as_ref().and_then(|rows| {
                covering_offset(
                    rows.iter().filter(|row| row.track_id == track_id),
                    time,
                    |row| row.time,
                    |row| row.moof_offset,
                )
            })
        }) {
            return Ok(hit);
        }
        let has_index = self.fragments.as_ref().is_some_and(|fragments| {
            !fragments.sidx.is_empty()
                || fragments.mfra.as_ref().is_some_and(|rows| !rows.is_empty())
        });
        if has_index {
            return Err(Error::SeekLimited {
                reason: "fragment index does not cover that time",
            });
        }
        if self
            .fragments
            .as_ref()
            .is_some_and(|fragments| fragments.walked.is_none())
        {
            self.walk_fragments(source)?;
        }
        self.fragments
            .as_ref()
            .and_then(|fragments| {
                fragments.walked.as_ref().and_then(|rows| {
                    covering_offset(
                        rows.iter().filter(|row| row.track_id == track_id),
                        time,
                        |row| row.time,
                        |row| row.moof_offset,
                    )
                })
            })
            .ok_or(Error::SeekLimited {
                reason: "fragmented file has no sync sample for that track",
            })
    }

    fn ensure_mfra(&mut self, source: &mut dyn Source) -> Result<(), Error> {
        let already = self
            .fragments
            .as_ref()
            .is_some_and(|fragments| fragments.mfra.is_some());
        if already || self.file_len < 16 {
            if let Some(fragments) = &mut self.fragments
                && fragments.mfra.is_none()
            {
                fragments.mfra = Some(Vec::new());
            }
            return Ok(());
        }
        // The index ends the file with an `mfro`: 16 bytes whose last four
        // are the `mfra`'s size. Without one the last bytes are a sample's,
        // and a size read from them points into the media.
        let mut tail = [0u8; 16];
        let at = self.file_len - 16;
        source.read_exact_at(at, &mut tail)?;
        let mfro = tail[..4] == 16u32.to_be_bytes() && tail[4..8] == *b"mfro";
        let size = u64::from(u32::from_be_bytes([tail[12], tail[13], tail[14], tail[15]]));
        if !mfro || size < 16 || size > self.file_len || size > MAX_METADATA_BYTES {
            if let Some(fragments) = &mut self.fragments {
                fragments.mfra = Some(Vec::new());
            }
            return Ok(());
        }
        let start = self.file_len - size;
        // An index that does not read leaves the fragments to be walked.
        let header = file_header(source, start, self.file_len).ok().flatten();
        let Some(header) = header else {
            if let Some(fragments) = &mut self.fragments {
                fragments.mfra = Some(Vec::new());
            }
            return Ok(());
        };
        if header.kind != *b"mfra" {
            if let Some(fragments) = &mut self.fragments {
                fragments.mfra = Some(Vec::new());
            }
            return Ok(());
        }
        let payload = parse::load_payload(source, &header, MAX_METADATA_BYTES)?;
        let mut budget = 0u32;
        let rows = fragment::parse_mfra(&payload, &mut budget)?;
        if let Some(fragments) = &mut self.fragments {
            fragments.mfra = Some(rows);
        }
        Ok(())
    }

    fn land_fragment(
        &mut self,
        source: &mut dyn Source,
        index: usize,
        ticks: i64,
    ) -> Result<(), Error> {
        self.seek_fragment(source, index, ticks)?;
        let mut steps = 0u32;
        while steps < 100_000 {
            steps += 1;
            if self.span_contains(index, ticks) || self.loaded_starts_after(index, ticks) {
                return Ok(());
            }
            if self.fragment_done() || !self.load_fragment(source, true)? {
                return Ok(());
            }
        }
        Err(Error::Limit {
            what: "fragment seek",
            value: u64::from(steps),
        })
    }

    fn loaded_starts_after(&self, index: usize, ticks: i64) -> bool {
        self.tracks
            .get(index)
            .and_then(|track| track.samples.first())
            .is_some_and(|sample| ticks < sample.dts)
    }

    fn snapshot(&self) -> Snapshot {
        Snapshot {
            tracks: self
                .tracks
                .iter()
                .map(|track| (track.samples.clone(), track.cursor, track.next_dts))
                .collect(),
            next: self
                .fragments
                .as_ref()
                .map(|fragments| (fragments.next, fragments.exhausted)),
        }
    }

    fn restore(&mut self, saved: Snapshot) {
        for (track, (samples, cursor, next_dts)) in self.tracks.iter_mut().zip(saved.tracks) {
            track.samples = samples;
            track.cursor = cursor;
            track.next_dts = next_dts;
        }
        restore_fragment_cursor(&mut self.fragments, saved.next);
    }

    /// The header duration is unknown. Keep the end of each track's last sample.
    /// The fragment cursor stays where reading left it.
    fn measure_fragments(&mut self, source: &mut dyn Source) -> Result<(), Error> {
        let ends = self.walk_fragments(source)?;
        for stream in &mut self.streams {
            if stream.params.duration_ticks != 0 {
                continue;
            }
            let Some((_, end)) = ends.iter().find(|(id, _)| *id == stream.params.track_id) else {
                continue;
            };
            if *end > 0 {
                stream.params.duration_ticks = u64::try_from(*end).unwrap_or(u64::MAX);
            }
        }
        Ok(())
    }

    /// Walk each top-level `moof` once, reading box headers and skipping `mdat`.
    /// Each fragment with a sync sample becomes a seek row at that sample's
    /// earliest presentation time. Returns the end of each track's last sample.
    fn walk_fragments(&mut self, source: &mut dyn Source) -> Result<Vec<(u32, i64)>, Error> {
        let Some(fragments) = &self.fragments else {
            return Ok(Vec::new());
        };
        let mut at = fragments.first;
        let mut ends: Vec<(u32, i64)> = self
            .streams
            .iter()
            .map(|stream| (stream.params.track_id, 0))
            .collect();
        let mut rows = Vec::new();
        let mut seen = 0u32;
        let mut allowance = RunAllowance::new(self.file_len);
        while at < self.file_len {
            seen = seen.saturating_add(1);
            if seen > MAX_ATOMS {
                return Err(Error::Limit {
                    what: "boxes",
                    value: u64::from(seen),
                });
            }
            let Some(header) = file_header(source, at, self.file_len)? else {
                break;
            };
            if header.kind == *b"mfra" {
                break;
            }
            if header.kind == *b"moof" {
                let payload = parse::load_payload(source, &header, MAX_METADATA_BYTES)?;
                let mut budget = 0u32;
                let groups = fragment::parse_moof(
                    &payload,
                    header.start,
                    &fragments.trex,
                    &ends,
                    &mut allowance,
                    &mut budget,
                )?;
                for group in groups {
                    if let Some(time) = group
                        .samples
                        .iter()
                        .filter(|sample| sample.keyframe)
                        .map(|sample| sample.pts)
                        .min()
                    {
                        rows.push(Tfra {
                            track_id: group.track_id,
                            time: u64::try_from(time).unwrap_or(0),
                            moof_offset: header.start,
                        });
                    }
                    let Some(last) = group.samples.last() else {
                        continue;
                    };
                    let end = last.dts.saturating_add(i64::from(last.duration));
                    if let Some(slot) = ends.iter_mut().find(|(id, _)| *id == group.track_id)
                        && end > slot.1
                    {
                        slot.1 = end;
                    }
                }
            }
            at = header.end;
        }
        if let Some(fragments) = &mut self.fragments {
            fragments.walked = Some(rows);
        }
        Ok(ends)
    }

    fn load_fragment(&mut self, source: &mut dyn Source, append: bool) -> Result<bool, Error> {
        let Some(fragments) = &mut self.fragments else {
            return Ok(false);
        };
        let mut at = fragments.next;
        if fragments.exhausted {
            return Ok(false);
        }
        let moof = loop {
            let Some(header) = file_header(source, at, self.file_len)? else {
                fragments.exhausted = true;
                return Ok(false);
            };
            // One packet or seek may pass many boxes and empty fragments, but
            // no more than a file may open with.
            parse::count_box(&mut fragments.passed)?;
            if header.kind == *b"moof" {
                break header;
            }
            if header.kind == *b"mfra" {
                fragments.exhausted = true;
                return Ok(false);
            }
            at = header.end;
        };
        let payload = parse::load_payload(source, &moof, MAX_METADATA_BYTES)?;
        let next_dts: Vec<(u32, i64)> = self
            .streams
            .iter()
            .zip(self.tracks.iter())
            .map(|(stream, track)| (stream.params.track_id, track.next_dts))
            .collect();
        let mut budget = 0u32;
        let groups = fragment::parse_moof(
            &payload,
            moof.start,
            &fragments.trex,
            &next_dts,
            &mut fragments.allowance,
            &mut budget,
        )?;
        if append {
            let held = self.tracks.iter().map(|track| track.samples.len());
            let added = groups.iter().map(|group| group.samples.len());
            let total = u64::try_from(held.chain(added).sum::<usize>()).unwrap_or(u64::MAX);
            if total > MAX_FILE_SAMPLES {
                return Err(Error::Limit {
                    what: "samples",
                    value: total,
                });
            }
        }
        let mut scan = moof.end;
        for _ in 0..8 {
            let Some(header) = file_header(source, scan, self.file_len)? else {
                break;
            };
            if header.kind == *b"mdat" || header.kind == *b"idat" {
                self.media.add(&header);
                scan = header.end;
                break;
            }
            if header.kind == *b"moof" || header.kind == *b"mfra" {
                break;
            }
            scan = header.end;
        }
        if !append {
            for track in &mut self.tracks {
                track.samples = Samples::default();
                track.cursor = 0;
            }
        }
        for group in groups {
            let Some(position) = self
                .streams
                .iter()
                .position(|stream| stream.params.track_id == group.track_id)
            else {
                continue;
            };
            let Some(track) = self.tracks.get_mut(position) else {
                continue;
            };
            if let Some(last) = group.samples.last() {
                track.next_dts = last.dts.saturating_add(i64::from(last.duration));
            }
            if append {
                let next = u64::try_from(track.samples.len()).unwrap_or(0)
                    + u64::try_from(group.samples.len()).unwrap_or(0);
                if next > MAX_SAMPLES {
                    return Err(Error::Limit {
                        what: "samples",
                        value: next,
                    });
                }
                track.samples.table_mut()?.extend(group.samples);
            } else {
                track.samples = Samples::Table(group.samples);
            }
        }
        if let Some(fragments) = &mut self.fragments {
            fragments.next = scan;
        }
        Ok(true)
    }
}

struct Snapshot {
    tracks: Vec<(Samples, usize, i64)>,
    next: Option<(u64, bool)>,
}

struct Landing {
    cursor: usize,
    dts: i64,
    keyframe: bool,
    preroll: u32,
    visited: u32,
}

/// The latest index row at or before `time`. A time before every row still
/// uses the first row, so the start of a file whose first sample is not at
/// zero can be opened.
fn covering_offset<T>(
    rows: impl Iterator<Item = T>,
    time: u64,
    row_time: impl Fn(&T) -> u64,
    row_offset: impl Fn(&T) -> u64,
) -> Option<u64> {
    let mut earliest: Option<(u64, u64)> = None;
    let mut covered: Option<(u64, u64)> = None;
    for row in rows {
        let at = row_time(&row);
        let offset = row_offset(&row);
        if earliest.is_none_or(|(earliest_time, _)| at < earliest_time) {
            earliest = Some((at, offset));
        }
        if at <= time && covered.is_none_or(|(covered_time, _)| at >= covered_time) {
            covered = Some((at, offset));
        }
    }
    covered.or(earliest).map(|(_, offset)| offset)
}

/// How many of the last samples can display after the last one decodes:
/// past the deepest reorder any picture codec allows.
const REORDER_TAIL: usize = 32;

fn locate(samples: Option<&Samples>, ticks: i64) -> Result<Landing, Error> {
    let Some(samples) = samples else {
        return Err(Error::SeekLimited {
            reason: "track has no sample index",
        });
    };
    if samples.is_empty() {
        return Err(Error::SeekLimited {
            reason: "track has no sample index",
        });
    }
    let Some(last) = samples.last() else {
        return Err(Error::SeekLimited {
            reason: "track has no sample index",
        });
    };
    let mut visited = 1u32;
    // `ticks` is a presentation time, and with reordered pictures the last
    // ones display after the last decode time ends. The track ends where
    // the latest of its last pictures stops showing.
    let end = (samples.len().saturating_sub(REORDER_TAIL)..samples.len())
        .filter_map(|index| samples.get(index))
        .map(|sample| sample.pts.saturating_add(i64::from(sample.duration)))
        .fold(last.dts.saturating_add(i64::from(last.duration)), i64::max);
    if ticks >= end {
        return Ok(Landing {
            cursor: samples.len(),
            dts: end,
            keyframe: false,
            preroll: 0,
            visited,
        });
    }
    let mut lo = 0usize;
    let mut hi = samples.len();
    while lo + 1 < hi {
        visited = visited.saturating_add(1);
        let mid = lo + (hi - lo) / 2;
        let Some(sample) = samples.get(mid) else {
            break;
        };
        if sample.dts <= ticks {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if ticks < samples.first().map(|sample| sample.dts).unwrap_or(0) {
        visited = visited.saturating_add(1);
        lo = 0;
    }
    let mut cursor = lo;
    while cursor > 0 && samples.get(cursor).is_some_and(|sample| !sample.keyframe) {
        visited = visited.saturating_add(1);
        cursor -= 1;
    }
    // `ticks` is a presentation time. With reordered pictures a sync sample
    // decodes before it displays, so the one found by decode time can still
    // display after `ticks`. Step back to a sync sample that does not.
    while cursor > 0 && samples.get(cursor).is_some_and(|sample| sample.pts > ticks) {
        let Some(earlier) = (0..cursor)
            .rev()
            .find(|index| samples.get(*index).is_some_and(|sample| sample.keyframe))
        else {
            break;
        };
        visited = visited.saturating_add(u32::try_from(cursor - earlier).unwrap_or(u32::MAX));
        cursor = earlier;
    }
    let Some(sample) = samples.get(cursor) else {
        return Err(Error::Missing { what: "sample" });
    };
    if !sample.keyframe {
        return Err(Error::SeekLimited {
            reason: "no sync sample at or before that time",
        });
    }
    let preroll = u32::try_from(lo.saturating_sub(cursor)).unwrap_or(u32::MAX);
    Ok(Landing {
        cursor,
        dts: sample.dts,
        keyframe: true,
        preroll,
        visited,
    })
}

fn locate_any(samples: &Samples, ticks: i64) -> usize {
    if samples.is_empty() {
        return 0;
    }
    let Some(last) = samples.last() else {
        return 0;
    };
    if ticks >= last.dts.saturating_add(i64::from(last.duration)) {
        return samples.len();
    }
    let mut lo = 0usize;
    let mut hi = samples.len();
    while lo + 1 < hi {
        let mid = lo + (hi - lo) / 2;
        if samples.get(mid).is_some_and(|sample| sample.dts <= ticks) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    if ticks < samples.first().map(|sample| sample.dts).unwrap_or(0) {
        0
    } else {
        lo
    }
}

fn scale_ticks(ticks: i64, from: u32, to: u32) -> i64 {
    if from == 0 || to == 0 {
        return 0;
    }
    let negative = ticks < 0;
    let scaled = u128::from(ticks.unsigned_abs()) * u128::from(to) / u128::from(from);
    let value = i64::try_from(scaled).unwrap_or(i64::MAX);
    if negative { -value } else { value }
}

#[cfg(test)]
mod grouped_audio;

#[cfg(test)]
mod tests {
    use super::{Media, covering_offset};
    use crate::parse::FileHeader;

    #[test]
    fn a_sample_is_media_only_inside_one_range_whatever_order_they_came_in() {
        let mut media = Media::default();
        for (payload_start, end) in [(500, 600), (100, 200), (300, 300), (100, 200), (120, 130)] {
            media.add(&FileHeader {
                kind: *b"mdat",
                start: payload_start - 8,
                end,
                payload_start,
            });
        }
        // The empty range and the one inside another are not kept.
        assert_eq!(media.ranges.len(), 2);
        for (offset, size) in [(100, 100), (150, 50), (500, 1), (599, 1), (0, 0)] {
            assert!(media.contains(offset, size), "{offset} {size}");
        }
        for (offset, size) in [
            (99, 1),
            (150, 51),
            (200, 1),
            (300, 1),
            (600, 1),
            (u64::MAX, 1),
        ] {
            assert!(!media.contains(offset, size), "{offset} {size}");
        }
    }

    #[test]
    fn a_time_before_the_first_index_row_uses_that_row() {
        let rows = [(1u32, 1_001u64, 10u64), (1, 5_000, 20), (2, 0, 30)];
        let video = |time| {
            covering_offset(
                rows.iter().copied().filter(|row| row.0 == 1),
                time,
                |row| row.1,
                |row| row.2,
            )
        };
        assert_eq!(video(0), Some(10));
        assert_eq!(video(4_000), Some(10));
        assert_eq!(video(5_000), Some(20));
        assert_eq!(video(9_000), Some(20));
    }
}
