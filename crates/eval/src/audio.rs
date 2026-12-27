//! The mixed PCM at one timeline time.
//!
//! Clips come from the engine mix. This module does not resample, fade, or
//! limit on its own. A muted track contributes nothing because the mix skips
//! it. A compound segment is the child draft's mix at the mapped time, and
//! the parent then applies that segment's volume, speed, and fades. A cycle,
//! a chain past the depth limit, or a material with no inlined draft
//! contributes no samples. Export passes [`ClockKind::Export`], so a missing
//! clip is an error. Playback can pass [`ClockKind::Playback`] and skip that
//! clip.

use std::cell::Cell;

use cutlass_codec::access::Pcm;
use cutlass_engine::{
    ClipPcm, ClockKind, Mix, MixResult, MixSpan, clip_part, contributes_sound, map_timeline,
    mix_inputs, placement_of, render,
};
use cutlass_model::{Draft, DraftId, MaterialRef, Micros, PlayedRows, Segment, SegmentId, Track};

use crate::nest::{MAX_WALKED_COMPOUNDS, descend, skips_child};
use crate::nest_sound::{self, Nests, Take};

use crate::Snapshot;

/// Why the mix did not return samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioError {
    /// Export is still waiting on samples for an audible clip.
    NotReady,
    /// The clip is text, a shape, or a solid color.
    NotMedia,
    /// The mix rate is zero.
    NoClock,
    /// The clip list and the draft did not match, or the mix refused the buffer.
    Mix,
    /// The sample source failed before the mix ran.
    Source,
}

impl std::fmt::Display for AudioError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let message = match self {
            Self::NotReady => "export is waiting for audio samples",
            Self::NotMedia => "text and shapes are not audio",
            Self::NoClock => "the mix has no sample rate",
            Self::Mix => "the mix refused the samples",
            Self::Source => "the audio source failed",
        };
        formatter.write_str(message)
    }
}

impl std::error::Error for AudioError {}

/// Sample rate, limiter kind, and how many PCM frames the source should return.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixWindow {
    pub rate: u32,
    pub limiter: i32,
    pub frames: u32,
}

/// Mixed PCM for the `window.frames` samples from `time` on: each sample is
/// the clips that cover that sample's own time.
///
/// `fill` is asked once per media segment the mix will hear, for the part
/// of the window that clip covers: from `time`, or from the clip's first
/// sample when it starts inside the window, and for no more frames than
/// are left of the clip. Inside a compound segment that time is the mapped
/// child time. A muted track is skipped first, so its source is not read.
/// A compound segment is filled from the child mix instead. The mix then
/// applies volume and fades, and leaves the rest of the window silent. A
/// window no clip sounds in is an empty buffer. The draft is not written.
pub fn audio_slice<F>(
    snapshot: &Snapshot<'_>,
    time: Micros,
    window: MixWindow,
    clock: ClockKind,
    mut fill: F,
) -> Result<MixResult, AudioError>
where
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, AudioError>,
{
    if window.rate == 0 {
        return Err(AudioError::NoClock);
    }
    let nesting = Nesting {
        ancestors: &[],
        left: &Cell::new(MAX_WALKED_COMPOUNDS),
    };
    let rows = PlayedRows::plain();
    mix_at(
        (snapshot.draft(), &rows),
        time,
        window,
        clock,
        &mut fill,
        nesting,
        None,
    )
}

/// [`audio_slice`] for windows mixed one after another: an export's video
/// frames, a preview's buffers.
///
/// A compound clip at another speed is stretched across its windows with
/// the child's sound either side of each, by what `nests` keeps of it, so
/// the stretch does not start again at every window; its child is then
/// asked for more than the window, from before it and past it. `nests` is
/// for one draft as it is: start a new one for another draft or after an
/// edit. Windows that do not follow each other start again by themselves.
pub fn audio_slice_kept<F>(
    snapshot: &Snapshot<'_>,
    time: Micros,
    window: MixWindow,
    clock: ClockKind,
    nests: &mut Nests,
    mut fill: F,
) -> Result<MixResult, AudioError>
where
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, AudioError>,
{
    if window.rate == 0 {
        return Err(AudioError::NoClock);
    }
    let kept = Some(Kept {
        nests,
        trail: "",
        backward: false,
    });
    let nesting = Nesting {
        ancestors: &[],
        left: &Cell::new(MAX_WALKED_COMPOUNDS),
    };
    let rows = PlayedRows::plain();
    mix_at(
        (snapshot.draft(), &rows),
        time,
        window,
        clock,
        &mut fill,
        nesting,
        kept,
    )
}

/// The compound clips followed from window to window, and the clips gone
/// into to reach the draft being mixed, which tell one use of a compound
/// clip from another.
struct Kept<'a> {
    nests: &'a mut Nests,
    trail: &'a str,
    /// The windows of the draft being mixed are asked last first: it is
    /// inside a reversed compound clip, and not inside a second one.
    backward: bool,
}

/// The mix of `draft`, sounding `rows` of it.
fn mix_at<F>(
    (draft, rows): (&Draft, &PlayedRows<'_>),
    time: Micros,
    window: MixWindow,
    clock: ClockKind,
    fill: &mut F,
    nesting: Nesting<'_>,
    mut kept: Option<Kept<'_>>,
) -> Result<MixResult, AudioError>
where
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, AudioError>,
{
    let span = MixSpan {
        time,
        frames: window.frames,
        rate: window.rate,
    };
    let mut clips = mix_inputs(draft, span);
    let segments = audible(draft, span);
    if clips.len() != segments.len() {
        return Err(AudioError::Mix);
    }
    let mut keep = Vec::with_capacity(clips.len());
    for (clip, (row, segment)) in clips.iter_mut().zip(segments) {
        clip.muted = !rows.heard(row);
        if clip.muted {
            keep.push(true);
            continue;
        }
        // The clip's part of the window: from its first sample in it, for
        // the frames it covers.
        let from = Micros(segment.target.start.0.saturating_add(clip.offset_us));
        let part = MixWindow {
            frames: clip.frames,
            ..window
        };
        let nest = Nest {
            time: from,
            window: part,
            speed: clip.speed,
        };
        let followed = kept.as_mut().map(|kept| Kept {
            nests: &mut *kept.nests,
            trail: kept.trail,
            backward: kept.backward,
        });
        match compound_pcm(draft, segment, nest, clock, fill, nesting, followed)? {
            Compound::Timed(pcm) => {
                clip.pcm = ClipPcm::Timed(pcm);
                keep.push(true);
            }
            Compound::Media => {
                clip.pcm = match kept.as_ref() {
                    // Which use of the clip this is, for a reader that
                    // follows it from window to window.
                    Some(kept) => nest_sound::asking(kept.trail, kept.backward, || {
                        fill(&segment.id, from, part.frames, part.rate)
                    })?,
                    None => fill(&segment.id, from, part.frames, part.rate)?,
                };
                keep.push(true);
            }
            Compound::Slice(mixed) => {
                clip.pcm = ClipPcm::Ready(mixed.pcm);
                keep.push(true);
            }
            Compound::Drop => keep.push(false),
        }
    }
    let clips: Vec<cutlass_engine::MixClip> = clips
        .into_iter()
        .zip(keep)
        .filter(|(_, heard)| *heard)
        .map(|(clip, _)| clip)
        .collect();
    let mix = Mix {
        rate: window.rate,
        limiter: window.limiter,
    };
    render(&mix, &clips, clock).map_err(|error| match error {
        cutlass_engine::EngineError::NotReady => AudioError::NotReady,
        cutlass_engine::EngineError::NotMedia => AudioError::NotMedia,
        cutlass_engine::EngineError::NoClock => AudioError::NoClock,
        _ => AudioError::Mix,
    })
}

/// The compounds a mix is inside, and how many more this window may go
/// into: one that plays the one inside it many times multiplies at every
/// level.
#[derive(Clone, Copy)]
struct Nesting<'a> {
    ancestors: &'a [DraftId],
    left: &'a Cell<u32>,
}

enum Compound {
    Media,
    Slice(MixResult),
    /// The clip's samples already at its speed, from a tape that follows
    /// it.
    Timed(Pcm),
    Drop,
}

/// A compound clip's part of the parent window: where it starts on the
/// parent timeline, its frames there, and the mean speed the parent's mix
/// will stretch it by.
#[derive(Clone, Copy)]
struct Nest {
    time: Micros,
    window: MixWindow,
    speed: f64,
}

/// Child frames one parent window may ask for: 100 s at 48 kHz, so a
/// stored speed of thousands does not mix minutes of child per window.
const MAX_CHILD_FRAMES: u32 = 4_800_000;

/// The child's mix for one parent window, on the child's own clock.
///
/// The parent's mix stretches the slice by the segment's speed, so the child
/// is mixed for the frames that speed reads: twice the window at 2x. A
/// reversed segment maps to the last child microsecond still to play, so
/// the child is mixed for the samples whose last is there, none before the
/// source range's start, and played last sample first.
fn compound_pcm<F>(
    draft: &Draft,
    segment: &Segment,
    nest: Nest,
    clock: ClockKind,
    fill: &mut F,
    nesting: Nesting<'_>,
    kept: Option<Kept<'_>>,
) -> Result<Compound, AudioError>
where
    F: FnMut(&SegmentId, Micros, u32, u32) -> Result<ClipPcm, AudioError>,
{
    let Some(MaterialRef::Draft(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return Ok(Compound::Media);
    };
    let Some(child) = material.draft.as_deref() else {
        return Ok(Compound::Drop);
    };
    if skips_child(draft, child, nesting.ancestors) {
        return Ok(Compound::Drop);
    }
    let Ok(map) = placement_of(draft, segment) else {
        return Ok(Compound::Drop);
    };
    let Ok(mapped) = map_timeline(&map, nest.time) else {
        return Ok(Compound::Drop);
    };
    let rate = nest.window.rate;
    if nesting.left.get() == 0 {
        return Ok(Compound::Drop);
    }
    nesting.left.set(nesting.left.get() - 1);
    let chain = descend(nesting.ancestors, &draft.id);
    let nesting = Nesting {
        ancestors: &chain,
        ..nesting
    };
    // Which rows sound is asked, not marked on a copy of all that is inside:
    // this runs for every few milliseconds of sound.
    let rows = PlayedRows::of(material, segment);
    let mut kept = kept;
    if let Some(kept) = kept.as_mut() {
        // Followed from window to window, the clip is stretched with its
        // child's sound around each one.
        let key = format!("{}/{}", kept.trail, segment.id.as_str());
        let mut tape = kept.nests.take(&key);
        let take = Take {
            time: nest.time,
            frames: nest.window.frames,
            rate,
        };
        let backward = kept.backward;
        let mut mix_child = |time: Micros, frames: u32| {
            let child_window = MixWindow {
                frames,
                ..nest.window
            };
            let inside = Some(Kept {
                nests: &mut *kept.nests,
                trail: &key,
                // A reversed clip asks its child the other way round.
                backward: backward != map.reverse,
            });
            mix_at(
                (child, &rows),
                time,
                child_window,
                clock,
                fill,
                nesting,
                inside,
            )
            .map(|mixed| mixed.pcm)
        };
        let timed = nest_sound::timed(&mut tape, draft, segment, &take, backward, &mut mix_child)?;
        if let Some(tape) = tape {
            kept.nests.keep(key, tape);
        }
        if let Some(timed) = timed {
            return Ok(Compound::Timed(timed));
        }
    }
    let speed = if nest.speed.is_finite() && nest.speed > 0.0 {
        nest.speed
    } else {
        1.0
    };
    let wanted = (f64::from(nest.window.frames) * speed)
        .ceil()
        .min(f64::from(MAX_CHILD_FRAMES)) as u32;
    let (start, frames) = if map.reverse {
        // Samples whose last is at `mapped`, none before the source start,
        // so each lands on the child time its parent sample maps to.
        let room = mapped.0.saturating_sub(map.source.start.0);
        if room < 0 {
            return Ok(Compound::Drop);
        }
        let frames = micros_to_frames_down(room, rate)
            .saturating_add(1)
            .min(wanted);
        let back = frames_to_micros(frames.saturating_sub(1), rate);
        (Micros(mapped.0.saturating_sub(back)), frames)
    } else {
        (mapped, wanted)
    };
    if frames == 0 {
        return Ok(Compound::Drop);
    }
    let child_window = MixWindow {
        frames,
        ..nest.window
    };
    let key = kept
        .as_ref()
        .map(|kept| format!("{}/{}", kept.trail, segment.id.as_str()));
    let inside = match (kept, key.as_deref()) {
        (Some(kept), Some(key)) => Some(Kept {
            nests: kept.nests,
            trail: key,
            backward: kept.backward != map.reverse,
        }),
        _ => None,
    };
    let mut mixed = mix_at(
        (child, &rows),
        start,
        child_window,
        clock,
        fill,
        nesting,
        inside,
    )?;
    if mixed.pcm.samples == 0 {
        return Ok(Compound::Drop);
    }
    if map.reverse {
        mixed.pcm = reversed(&mixed.pcm).ok_or(AudioError::Mix)?;
    }
    Ok(Compound::Slice(mixed))
}

/// `frames` samples at `rate`, in microseconds, rounded down.
fn frames_to_micros(frames: u32, rate: u32) -> i64 {
    if rate == 0 {
        return 0;
    }
    i64::try_from(i128::from(frames) * 1_000_000 / i128::from(rate)).unwrap_or(i64::MAX)
}

/// Whole sample periods at `rate` in `micros`, rounded down.
fn micros_to_frames_down(micros: i64, rate: u32) -> u32 {
    if micros <= 0 {
        return 0;
    }
    let frames = i128::from(micros) * i128::from(rate) / 1_000_000;
    u32::try_from(frames).unwrap_or(u32::MAX)
}

/// `pcm` with its frames in the other order and each frame's channels kept.
fn reversed(pcm: &Pcm) -> Option<Pcm> {
    let samples = pcm.as_f32()?;
    let channels = pcm.layout.len().max(1);
    let flipped: Vec<f32> = samples.chunks(channels).rev().flatten().copied().collect();
    Pcm::from_f32(pcm.rate, pcm.layout.clone(), flipped).ok()
}

/// The segments [`mix_inputs`] lists for `span`, in its order, each with
/// its row.
fn audible(draft: &Draft, span: MixSpan) -> Vec<(&Track, &Segment)> {
    let mut segments = Vec::new();
    for track in &draft.tracks {
        for segment in &track.segments {
            // The window first, as the engine's list checks it.
            if clip_part(&segment.target, span).is_some() && contributes_sound(draft, segment) {
                segments.push((track, segment));
            }
        }
    }
    segments
}

#[cfg(test)]
mod tests {
    use cutlass_codec::access::{ChannelLayout, Pcm};
    use cutlass_engine::{ClipPcm, ClockKind, MixResult};
    use cutlass_model::{
        Draft, LinkPair, MaterialAudio, MaterialAudioFade, MaterialDraft, MaterialId,
        MaterialVideo, Micros, Relationship, Segment, SegmentId, TimeRange, Track, TrackAttribute,
        TrackType,
    };

    use super::{AudioError, MixWindow, audio_slice};
    use crate::Snapshot;

    fn tone(value: f32) -> Pcm {
        Pcm::from_f32(4_000, ChannelLayout::mono(), vec![value; 4]).expect("pcm")
    }

    fn draft_with(volume: f64, attribute: TrackAttribute) -> (Draft, SegmentId) {
        let mut draft = Draft::empty("draft");
        let mut track = Track::main("audio");
        track.kind = TrackType::Audio;
        track.attribute = attribute;
        let mut segment = Segment::new("clip", "audio", TimeRange::new(0, 1_000_000));
        segment.volume = volume;
        let id = segment.id.clone();
        track.segments.push(segment);
        draft.tracks = vec![track];
        (draft, id)
    }

    #[test]
    fn compounds_played_over_and_over_inside_each_other_are_mixed_a_number_of_times() {
        use crate::nest::MAX_WALKED_COMPOUNDS;

        let (mut draft, _) = draft_with(1.0, TrackAttribute::default());
        for level in 0..20 {
            let mut outer = Draft::empty(format!("level-{level}"));
            outer.materials.drafts.push(MaterialDraft {
                id: "nest".into(),
                draft: Some(Box::new(draft)),
                ..MaterialDraft::default()
            });
            let lane = outer.tracks[0].clone();
            outer.tracks.clear();
            for copy in 0..3 {
                let mut lane = lane.clone();
                lane.id = format!("lane-{copy}").into();
                let mut segment =
                    Segment::new(format!("nest-{copy}"), "nest", TimeRange::new(0, 1_000_000));
                segment.source_range = Some(TimeRange::new(0, 1_000_000));
                lane.segments.push(segment);
                outer.tracks.push(lane);
            }
            draft = outer;
        }
        // 3.4 billion of the clip at the bottom, if all were mixed.
        let mut asked = 0_u32;
        audio_slice(
            &Snapshot::new(&draft),
            Micros(0),
            MixWindow {
                frames: 4,
                rate: 4_000,
                limiter: 0,
            },
            ClockKind::Export,
            |_, _, _, _| {
                asked += 1;
                Ok(ClipPcm::Ready(tone(0.001)))
            },
        )
        .expect("mix");
        assert!(asked > 0 && asked <= MAX_WALKED_COMPOUNDS, "{asked}");
    }

    #[test]
    fn volume_is_the_mix_gain_and_a_missing_export_clip_waits() {
        let (draft, id) = draft_with(0.5, TrackAttribute::default());
        let before = draft.clone();
        let window = MixWindow {
            rate: 4_000,
            limiter: 0,
            frames: 4,
        };
        let mixed = audio_slice(
            &Snapshot::new(&draft),
            Micros(0),
            window,
            ClockKind::Export,
            |segment, when, frames, rate| {
                assert_eq!(segment, &id);
                assert_eq!(when, Micros(0));
                assert_eq!(frames, 4);
                assert_eq!(rate, 4_000);
                Ok(ClipPcm::Ready(tone(1.0)))
            },
        )
        .expect("mix");
        assert_eq!(mixed.contributed, 1);
        assert_eq!(mixed.pcm.as_f32(), Some(&[0.5, 0.5, 0.5, 0.5][..]));
        assert_eq!(draft, before);

        let missing = audio_slice(
            &Snapshot::new(&draft),
            Micros(0),
            window,
            ClockKind::Export,
            |_, _, _, _| Ok(ClipPcm::Missing),
        );
        assert_eq!(missing, Err(AudioError::NotReady));

        let skipped = audio_slice(
            &Snapshot::new(&draft),
            Micros(0),
            window,
            ClockKind::Playback,
            |_, _, _, _| Ok(ClipPcm::Missing),
        )
        .expect("playback skip");
        assert_eq!(skipped.contributed, 0);
        assert_eq!(skipped.pcm.samples, 0);
        assert_eq!(draft, before);
    }

    #[test]
    fn a_muted_track_or_a_deactivated_clip_contributes_no_samples() {
        let (muted, _) = draft_with(1.0, TrackAttribute(TrackAttribute::MUTE));
        let (mut off, _) = draft_with(1.0, TrackAttribute::default());
        off.tracks[0].segments[0].visible = false;
        for draft in [muted, off] {
            silent(&draft);
        }
    }

    fn silent(draft: &Draft) {
        let window = MixWindow {
            rate: 4_000,
            limiter: 0,
            frames: 4,
        };
        let mut asked = false;
        let mixed = audio_slice(
            &Snapshot::new(draft),
            Micros(0),
            window,
            ClockKind::Export,
            |_, _, _, _| {
                asked = true;
                Ok(ClipPcm::Missing)
            },
        )
        .expect("mute");
        assert!(!asked);
        assert_eq!(mixed.contributed, 0);
        assert_eq!(mixed.pcm.samples, 0);
    }

    #[test]
    fn a_separated_picture_sound_is_heard_once() {
        let mut draft = Draft::empty("draft");
        let mut video = MaterialVideo::new("picture");
        video.path = "clip.mp4".to_owned();
        draft.materials.videos.push(video);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("sound"),
            kind: "video_original_sound".to_owned(),
            path: "clip.mp4".to_owned(),
            video_id: MaterialId::new("picture"),
            ..MaterialAudio::default()
        });
        draft.tracks[0].segments.push(Segment::new(
            "picture",
            "picture",
            TimeRange::new(0, 1_000_000),
        ));
        let mut lane = Track::main("sound");
        lane.kind = TrackType::Audio;
        lane.segments
            .push(Segment::new("sound", "sound", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(lane);
        draft.relationships.push(Relationship {
            kind: "linkage".to_owned(),
            id_to_id: vec![LinkPair {
                owner: SegmentId::new("picture"),
                dependent: SegmentId::new("sound"),
            }],
            ..Relationship::default()
        });
        let window = MixWindow {
            rate: 4_000,
            limiter: 0,
            frames: 4,
        };
        let mut asked = 0;
        let mixed = audio_slice(
            &Snapshot::new(&draft),
            Micros(0),
            window,
            ClockKind::Playback,
            |segment, _, _, _| {
                asked += 1;
                assert_eq!(segment.as_str(), "sound");
                Ok(ClipPcm::Ready(tone(1.0)))
            },
        )
        .expect("mix");
        assert_eq!(asked, 1);
        assert_eq!(mixed.contributed, 1);
        assert_eq!(mixed.pcm.as_f32(), Some(&[1.0, 1.0, 1.0, 1.0][..]));
    }

    fn window() -> MixWindow {
        MixWindow {
            rate: 4_000,
            limiter: 0,
            frames: 4,
        }
    }

    fn child_tone(id: &str, volume: f64, start: i64, duration: i64) -> Draft {
        let mut draft = Draft::empty(id);
        let mut track = Track::main("child-track");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("child-clip", "tone", TimeRange::new(start, duration));
        segment.volume = volume;
        track.segments.push(segment);
        draft.tracks = vec![track];
        draft
    }

    fn compound_audio(
        id: &str,
        child: Draft,
        volume: f64,
        source: TimeRange,
        target: TimeRange,
    ) -> Draft {
        let mut draft = Draft::empty(id);
        draft.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft: Some(Box::new(child)),
            ..MaterialDraft::default()
        });
        let mut track = Track::main("parent-track");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("compound", "nest", target);
        segment.volume = volume;
        segment.source_range = Some(source);
        track.segments.push(segment);
        draft.tracks = vec![track];
        draft
    }

    fn span(start: i64, duration: i64) -> TimeRange {
        TimeRange::new(start, duration)
    }

    fn asked(draft: &Draft, time: i64) -> (MixResult, Vec<(SegmentId, Micros)>) {
        let mut heard = Vec::new();
        let mixed = audio_slice(
            &Snapshot::new(draft),
            Micros(time),
            window(),
            ClockKind::Export,
            |segment, when, frames, rate| {
                // A clip is asked for the part of the window it covers. The
                // tone is the whole window either way, so the mix has to cut
                // it where the clip ends.
                assert!((1..=4).contains(&frames), "{frames} frames");
                assert_eq!(rate, 4_000);
                heard.push((segment.clone(), when));
                Ok(ClipPcm::Ready(tone(1.0)))
            },
        )
        .expect("mix");
        (mixed, heard)
    }

    /// A second of full-scale tone at 48 kHz on a clip that starts at
    /// `start`, with a 20 ms fade in and a 60 ms fade out, mixed the way
    /// playback and export mix: one window of `frames` after another.
    fn faded_second(clock: ClockKind, start: i64, frames: u32) -> Vec<f32> {
        let (mut draft, _) = draft_with(1.0, TrackAttribute::default());
        draft.tracks[0].segments[0].target = TimeRange::new(start, 1_000_000);
        draft.materials.audio_fades.push(MaterialAudioFade {
            id: "fade".into(),
            fade_type: 2,
            fade_in_duration: Micros(20_000),
            fade_out_duration: Micros(60_000),
            ..MaterialAudioFade::default()
        });
        draft.tracks[0].segments[0]
            .extra_material_refs
            .push("fade".into());
        let window = MixWindow {
            rate: 48_000,
            limiter: 0,
            frames,
        };
        let step = i64::from(frames) * 1_000_000 / 48_000;
        let mut heard = Vec::new();
        let mut time = start;
        while time < start + 1_000_000 {
            let mixed = audio_slice(
                &Snapshot::new(&draft),
                Micros(time),
                window,
                clock,
                |_, _, count, rate| {
                    let tone = vec![1.0; usize::try_from(count).expect("count")];
                    Ok(ClipPcm::Ready(
                        Pcm::from_f32(rate, ChannelLayout::mono(), tone).expect("pcm"),
                    ))
                },
            )
            .expect("mix");
            heard.extend_from_slice(mixed.pcm.as_f32().expect("f32"));
            time += step;
        }
        heard
    }

    #[test]
    fn a_fade_ramps_the_clip_edges_and_leaves_its_middle_at_full_level() {
        // 10 ms windows are shorter than both fades, 50 ms ones shorter
        // than the fade out: either used to fade every window end to end.
        for frames in [480, 2_400] {
            let heard = faded_second(ClockKind::Export, 0, frames);
            assert_eq!(heard.len(), 48_000);
            assert_eq!(heard[0], 0.0);
            for (index, sample) in heard[..960].iter().enumerate() {
                assert_eq!(*sample, index as f32 / 960.0, "fade in at {index}");
            }
            assert!(
                heard[960..45_120].iter().all(|sample| *sample == 1.0),
                "the middle is not at full level with {frames} frame windows"
            );
            for (index, sample) in heard[45_120..].iter().enumerate() {
                let left = (2_879 - index) as f32 / 2_880.0;
                assert!((sample - left).abs() < 1.0e-6, "fade out at {index}");
            }
            assert_eq!(heard[47_999], 0.0);
            // Playback hears what export writes.
            assert_eq!(faded_second(ClockKind::Playback, 0, frames), heard);
            // A clip placed later on the timeline fades the same way.
            assert_eq!(faded_second(ClockKind::Export, 3_000_000, frames), heard);
        }
    }

    /// Where the edged clip starts: 12.5 ms, which is 600 samples at 48 kHz
    /// and on neither a 10 ms nor a 50 ms window boundary. It is a second
    /// long, so its end is on neither as well.
    const EDGE_START: i64 = 12_500;

    /// A second of sound from 12.5 ms on, with a 20 ms fade in and a 60 ms
    /// fade out when `fade` is set.
    fn edged(fade: bool) -> Draft {
        let (mut draft, _) = draft_with(1.0, TrackAttribute::default());
        draft.tracks[0].segments[0].target = TimeRange::new(EDGE_START, 1_000_000);
        if fade {
            add_fade(&mut draft);
        }
        draft
    }

    /// A 20 ms fade in and a 60 ms fade out on `draft`'s first clip.
    fn add_fade(draft: &mut Draft) {
        draft.materials.audio_fades.push(MaterialAudioFade {
            id: "fade".into(),
            fade_type: 2,
            fade_in_duration: Micros(20_000),
            fade_out_duration: Micros(60_000),
            ..MaterialAudioFade::default()
        });
        draft.tracks[0].segments[0]
            .extra_material_refs
            .push("fade".into());
    }

    /// The first 1.1 s of `draft` at 48 kHz, mixed the way playback and
    /// export mix: one window of `frames` after another, a window with no
    /// sound in it being silence. The one media clip is a file that goes on
    /// past the clip: its sample `k` is `source(k)`, and the clip starts at
    /// `clip_start` in its own draft. Returns the mix, and how many frames
    /// of the file were asked for in all.
    fn windows(
        draft: &Draft,
        clock: ClockKind,
        frames: u32,
        clip_start: i64,
        source: impl Fn(i64) -> f32,
    ) -> (Vec<f32>, u64) {
        let window = MixWindow {
            rate: 48_000,
            limiter: 0,
            frames,
        };
        let step = i64::from(frames) * 1_000_000 / 48_000;
        let mut heard = Vec::new();
        let mut asked = 0;
        let mut time = 0;
        while time < 1_100_000 {
            let mixed = audio_slice(
                &Snapshot::new(draft),
                Micros(time),
                window,
                clock,
                |_, when, count, rate| {
                    assert_eq!(rate, 48_000);
                    asked += u64::from(count);
                    let into = (when.0 - clip_start) * 48;
                    assert_eq!(into % 1_000, 0, "asked between two samples, at {when:?}");
                    let first = into / 1_000;
                    let samples = (first..first + i64::from(count)).map(&source).collect();
                    Ok(ClipPcm::Ready(
                        Pcm::from_f32(rate, ChannelLayout::mono(), samples).expect("pcm"),
                    ))
                },
            )
            .expect("mix");
            let got = mixed.pcm.samples;
            assert!(
                got == 0 || got == frames,
                "the window at {time} is {got} frames, not {frames}"
            );
            heard.extend_from_slice(mixed.pcm.as_f32().expect("f32"));
            time += step;
            heard.resize(usize::try_from(time * 48 / 1_000).expect("length"), 0.0);
        }
        (heard, asked)
    }

    /// The file's sample `k`: never zero, and different at every `k`.
    fn ramp(k: i64) -> f32 {
        (k + 1) as f32 / 48_000.0
    }

    /// `heard` is silence, then the file from its first sample for a second,
    /// then silence, and the file was read for that second only.
    fn assert_edged_ramp(heard: &[f32], asked: u64, case: &str) {
        assert!(
            heard[..600].iter().all(|sample| *sample == 0.0),
            "{case}: sound before the clip starts"
        );
        for (k, sample) in heard[600..48_600].iter().enumerate() {
            assert_eq!(*sample, ramp(k as i64), "{case}: the clip's sample {k}");
        }
        assert!(
            heard[48_600..].iter().all(|sample| *sample == 0.0),
            "{case}: sound after the clip ends"
        );
        assert_eq!(asked, 48_000, "{case}: frames read from the file");
    }

    /// `heard` is silence, then a full-scale tone that fades in over the
    /// clip's first 20 ms and out over its last 60 ms, then silence.
    fn assert_edged_fades(heard: &[f32], case: &str) {
        assert!(
            heard[..600].iter().all(|sample| *sample == 0.0),
            "{case}: sound before the clip starts"
        );
        for (index, sample) in heard[600..1_560].iter().enumerate() {
            assert_eq!(*sample, index as f32 / 960.0, "{case}: fade in at {index}");
        }
        assert!(
            heard[1_560..45_720].iter().all(|sample| *sample == 1.0),
            "{case}: the middle is not at full level"
        );
        for (index, sample) in heard[45_720..48_600].iter().enumerate() {
            let left = (2_879 - index) as f32 / 2_880.0;
            assert!(
                (sample - left).abs() < 1.0e-6,
                "{case}: fade out at {index}"
            );
        }
        assert!(
            heard[48_600..].iter().all(|sample| *sample == 0.0),
            "{case}: sound after the clip ends"
        );
    }

    #[test]
    fn a_clip_that_starts_and_ends_inside_mix_windows_is_heard_from_its_first_sample_to_its_last() {
        // In 10 ms windows the clip starts 2.5 ms into the second window; in
        // 50 ms ones, 12.5 ms into the first. A window used to hear a clip
        // only when the clip covered the window's own start, and then for
        // the whole window.
        for frames in [480, 2_400] {
            for clock in [ClockKind::Export, ClockKind::Playback] {
                let case = format!("{clock:?} in {frames} frame windows");
                let (heard, asked) = windows(&edged(false), clock, frames, EDGE_START, ramp);
                assert_eq!(heard.len(), 52_800);
                assert_edged_ramp(&heard, asked, &case);
                let (heard, _) = windows(&edged(true), clock, frames, EDGE_START, |_| 1.0);
                assert_edged_fades(&heard, &case);
            }
        }
    }

    #[test]
    fn a_nested_clip_and_a_compound_keep_their_edges_inside_mix_windows() {
        let whole = span(0, 1_100_000);
        // The edged clip inside a compound that covers every window, and a
        // compound placed as the edged clip is, over a child clip that goes
        // on for a second after the compound ends.
        let inner = |fade| compound_audio("parent", edged(fade), 1.0, whole.clone(), whole.clone());
        let outer = |fade| {
            let mut draft = compound_audio(
                "parent",
                child_tone("child", 1.0, 0, 2_000_000),
                1.0,
                span(0, 1_000_000),
                span(EDGE_START, 1_000_000),
            );
            if fade {
                add_fade(&mut draft);
            }
            draft
        };
        for frames in [480, 2_400] {
            for clock in [ClockKind::Export, ClockKind::Playback] {
                let case = format!("a nested clip, {clock:?} in {frames} frame windows");
                let (heard, asked) = windows(&inner(false), clock, frames, EDGE_START, ramp);
                assert_edged_ramp(&heard, asked, &case);
                let (heard, _) = windows(&inner(true), clock, frames, EDGE_START, |_| 1.0);
                assert_edged_fades(&heard, &case);

                let case = format!("a compound, {clock:?} in {frames} frame windows");
                let (heard, asked) = windows(&outer(false), clock, frames, 0, ramp);
                assert_edged_ramp(&heard, asked, &case);
                let (heard, _) = windows(&outer(true), clock, frames, 0, |_| 1.0);
                assert_edged_fades(&heard, &case);
            }
        }
    }

    #[test]
    fn a_nested_draft_is_one_slice_with_the_parent_gain_and_fade() {
        let full = span(0, 1_000_000);
        let draft = compound_audio(
            "parent",
            child_tone("child", 0.5, 0, 1_000_000),
            0.5,
            full.clone(),
            full.clone(),
        );
        let before = draft.clone();
        let (mixed, heard) = asked(&draft, 0);
        assert_eq!(heard.len(), 1);
        assert_eq!(heard[0].0.as_str(), "child-clip");
        assert_eq!(mixed.contributed, 1);
        assert_eq!(mixed.pcm.as_f32(), Some(&[0.25; 4][..]));
        assert_eq!(draft, before);

        let mapped = compound_audio(
            "parent",
            child_tone("child", 1.0, 1_000, 1_000),
            1.0,
            span(1_000, 1_000),
            span(0, 1_000),
        );
        let (mixed, heard) = asked(&mapped, 0);
        assert_eq!(heard.len(), 1);
        assert_eq!(heard[0].1, Micros(1_000));
        assert_eq!(mixed.pcm.as_f32(), Some(&[1.0; 4][..]));

        let mut faded = compound_audio(
            "parent",
            child_tone("child", 1.0, 0, 1_000_000),
            1.0,
            full.clone(),
            full,
        );
        faded.materials.audio_fades.push(MaterialAudioFade {
            id: "fade".into(),
            fade_type: 2,
            fade_in_duration: Micros(1_000_000),
            ..MaterialAudioFade::default()
        });
        faded.tracks[0].segments[0]
            .extra_material_refs
            .push("fade".into());
        // The fade in runs the parent clip's whole second, so a window is
        // as far up the ramp as it is into the clip.
        let (mixed, _) = asked(&faded, 0);
        let samples = mixed.pcm.as_f32().expect("f32");
        assert_eq!(samples[0], 0.0);
        assert!((samples[3] - 3.0 / 4_000.0).abs() < 1.0e-7);
        let (mixed, _) = asked(&faded, 500_000);
        let samples = mixed.pcm.as_f32().expect("f32");
        assert_eq!(samples[0], 0.5);
        assert!((samples[3] - 2_003.0 / 4_000.0).abs() < 1.0e-6);
    }

    /// One parent window of `window()` at `time`, with every clip asked for
    /// a buffer whose samples are their own child time in seconds.
    fn timed(draft: &Draft, time: i64) -> (Vec<f32>, Vec<(Micros, u32)>) {
        let mut asks = Vec::new();
        let mixed = audio_slice(
            &Snapshot::new(draft),
            Micros(time),
            window(),
            ClockKind::Export,
            |_, when, frames, rate| {
                asks.push((when, frames));
                let samples = (0..frames)
                    .map(|k| {
                        let micros = when.0 + i64::from(k) * 1_000_000 / i64::from(rate);
                        micros as f32 / 1_000_000.0
                    })
                    .collect();
                Ok(ClipPcm::Ready(
                    Pcm::from_f32(rate, ChannelLayout::mono(), samples).expect("pcm"),
                ))
            },
        )
        .expect("mix");
        (mixed.pcm.as_f32().expect("f32").to_vec(), asks)
    }

    #[test]
    fn a_compound_at_twice_the_speed_mixes_twice_the_child_and_fills_its_window() {
        let mut fast = compound_audio(
            "parent",
            child_tone("child", 1.0, 0, 2_000_000),
            1.0,
            span(0, 2_000_000),
            span(0, 1_000_000),
        );
        fast.tracks[0].segments[0].speed = 2.0;
        fast.tracks[0].segments[0].is_tone_modify = true;
        let (heard, asks) = timed(&fast, 0);
        // The child is asked for the 2 ms that 1 ms of the parent reads.
        assert_eq!(asks, [(Micros(0), 8)]);
        assert_eq!(heard.len(), 4);
        assert!(heard[1..].iter().all(|sample| *sample > 0.0), "{heard:?}");
        // The next window starts where this one stopped in the child.
        let (_, asks) = timed(&fast, 1_000);
        assert_eq!(asks, [(Micros(2_000), 8)]);
    }

    /// A compound clip keeps its place when its inside is emptied or cut
    /// to end before the clip's cut starts: it mixes as silence there.
    #[test]
    fn a_compound_its_inside_does_not_reach_is_silent() {
        let mut child = child_tone("child", 1.0, 0, 2_000_000);
        child.duration = Micros(2_000_000);
        let past = compound_audio(
            "parent",
            child,
            1.0,
            span(3_000_000, 1_000_000),
            span(0, 1_000_000),
        );
        let (heard, asks) = timed(&past, 0);
        assert!(asks.is_empty(), "{asks:?}");
        assert!(heard.iter().all(|sample| *sample == 0.0), "{heard:?}");
        let mut empty = Draft::empty("child");
        empty.duration = Micros(0);
        let emptied = compound_audio("parent", empty, 1.0, span(0, 1_000_000), span(0, 1_000_000));
        let (heard, asks) = timed(&emptied, 500_000);
        assert!(asks.is_empty(), "{asks:?}");
        assert!(heard.iter().all(|sample| *sample == 0.0), "{heard:?}");
    }

    #[test]
    fn a_reversed_compound_plays_its_child_backward_over_the_whole_window() {
        let mut backward = compound_audio(
            "parent",
            child_tone("child", 1.0, 0, 1_000_000),
            1.0,
            span(0, 1_000_000),
            span(0, 1_000_000),
        );
        backward.tracks[0].segments[0].reverse = true;
        let (heard, asks) = timed(&backward, 0);
        // The parent's first sample is the child's last microsecond.
        assert_eq!(asks, [(Micros(999_249), 4)]);
        let expected = [0.999_999_f32, 0.999_749, 0.999_499, 0.999_249];
        for (sample, want) in heard.iter().zip(expected) {
            assert!((sample - want).abs() < 1e-6, "{heard:?}");
        }
        assert_eq!(heard.len(), 4);
    }

    #[test]
    fn speed_reverse_and_a_cycle_choose_whether_the_child_is_heard() {
        let mut reversed = compound_audio(
            "parent",
            child_tone("child", 1.0, 0, 100),
            1.0,
            span(0, 1_000),
            span(0, 1_000),
        );
        reversed.tracks[0].segments[0].reverse = true;
        let (silent, heard) = asked(&reversed, 0);
        assert!(heard.is_empty());
        assert_eq!(silent.contributed, 0);
        // The compound ends 100 us on, before the window's second sample
        // 250 us on, so the child is the first sample and the rest is silent.
        let (mixed, heard) = asked(&reversed, 900);
        assert_eq!(heard.len(), 1);
        assert_eq!(mixed.pcm.as_f32(), Some(&[1.0, 0.0, 0.0, 0.0][..]));

        let cycle = compound_audio(
            "parent",
            child_tone("parent", 1.0, 0, 1_000_000),
            1.0,
            span(0, 1_000_000),
            span(0, 1_000_000),
        );
        let (mixed, heard) = asked(&cycle, 0);
        assert!(heard.is_empty());
        assert_eq!(mixed.contributed, 0);

        let echoed = compound_audio(
            "mid",
            child_tone("outer", 1.0, 0, 1_000_000),
            1.0,
            span(0, 1_000_000),
            span(0, 1_000_000),
        );
        let outer = compound_audio("outer", echoed, 1.0, span(0, 1_000_000), span(0, 1_000_000));
        let (mixed, heard) = asked(&outer, 0);
        assert!(heard.is_empty());
        assert_eq!(mixed.contributed, 0);

        let mut stalled = compound_audio(
            "parent",
            child_tone("child", 1.0, 0, 1_000_000),
            1.0,
            span(0, 1_000_000),
            span(0, 1_000_000),
        );
        stalled.tracks[0].segments[0].speed = 0.0;
        let mut sibling = Track::main("sibling-track");
        sibling.kind = TrackType::Audio;
        sibling
            .segments
            .push(Segment::new("sibling", "tone", span(0, 1_000_000)));
        stalled.tracks.push(sibling);
        let (mixed, heard) = asked(&stalled, 0);
        assert_eq!(heard.len(), 1);
        assert_eq!(heard[0].0.as_str(), "sibling");
        assert_eq!(mixed.pcm.as_f32(), Some(&[1.0; 4][..]));
    }

    #[test]
    fn a_missing_child_a_mute_and_a_deep_chain_add_no_samples() {
        let mut path = Draft::empty("parent");
        path.materials.drafts.push(MaterialDraft {
            id: "nest".into(),
            draft_file_path: "missing.json".into(),
            ..MaterialDraft::default()
        });
        let mut track = Track::main("parent-track");
        track.kind = TrackType::Audio;
        let mut segment = Segment::new("compound", "nest", span(0, 1_000_000));
        segment.source_range = Some(span(0, 1_000_000));
        track.segments.push(segment);
        path.tracks = vec![track];
        let (mixed, heard) = asked(&path, 0);
        assert!(heard.is_empty());
        assert_eq!(mixed.contributed, 0);

        let mut muted = compound_audio(
            "parent",
            child_tone("child", 1.0, 0, 1_000_000),
            1.0,
            span(0, 1_000_000),
            span(0, 1_000_000),
        );
        muted.tracks[0].attribute = TrackAttribute(TrackAttribute::MUTE);
        let (mixed, heard) = asked(&muted, 0);
        assert!(heard.is_empty());
        assert_eq!(mixed.contributed, 0);

        let waiting = audio_slice(
            &Snapshot::new(&compound_audio(
                "parent",
                child_tone("child", 1.0, 0, 1_000_000),
                1.0,
                span(0, 1_000_000),
                span(0, 1_000_000),
            )),
            Micros(0),
            window(),
            ClockKind::Export,
            |_, _, _, _| Ok(ClipPcm::Missing),
        );
        assert_eq!(waiting, Err(AudioError::NotReady));

        let mut deep = child_tone("tone", 1.0, 0, 1_000_000);
        for index in 0..33 {
            deep = compound_audio(
                &format!("level-{index}"),
                deep,
                1.0,
                span(0, 1_000_000),
                span(0, 1_000_000),
            );
        }
        let (mixed, heard) = asked(&deep, 0);
        assert!(heard.is_empty());
        assert_eq!(mixed.contributed, 0);

        let nested = compound_audio(
            "outer",
            compound_audio(
                "inner",
                child_tone("tone", 1.0, 0, 1_000_000),
                1.0,
                span(0, 1_000_000),
                span(0, 1_000_000),
            ),
            1.0,
            span(0, 1_000_000),
            span(0, 1_000_000),
        );
        let (mixed, heard) = asked(&nested, 0);
        assert_eq!(heard.len(), 1);
        assert_eq!(mixed.pcm.as_f32(), Some(&[1.0; 4][..]));
    }
}
