//! A clip's own sound settings, as every shell reads and changes them:
//! Normalize loudness, Fill channel and the Voice changer.
//!
//! Which clips hold a sound, and which take a voice, is decided here once,
//! so the desktop's Audio panel and the phones' sound tools agree. Each
//! change is the session's own request; a shell applies the list as one
//! undo step.

use cutlass_model::{
    Draft, FillChannel, MaterialRef, Normalize, SegmentId, Track, TrackAttribute, TrackType,
    VoiceChange,
};
use cutlass_session::Request;

/// A clip's sound settings.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipSound {
    pub normalize: Option<Normalize>,
    pub fill: Option<FillChannel>,
    pub voice: Option<VoiceChange>,
    /// Whether a voice can go on it: a compound clip's voice is changed on
    /// the clips inside it.
    pub takes_voice: bool,
}

/// Said when no clip asked about can hold a sound.
pub const NO_SOUND_CLIP: &str = "pick a clip with sound on a lane that is not locked";

/// Said when no clip asked about takes a voice.
pub const NO_VOICE_CLIP: &str = "a voice goes on a clip with its own sound, not a compound";

/// Whether the clips on `track` can hold a sound and it is not locked.
fn takes_sound(track: &Track) -> bool {
    matches!(
        track.kind,
        TrackType::Audio | TrackType::Video | TrackType::Mixed
    ) && !track.attribute.contains(TrackAttribute::LOCK)
}

/// Whether clip `segment_id` of `draft` can hold a sound and is on a lane
/// that is not locked: `Some(true)` for a compound clip, `Some(false)` for
/// any other, `None` when it cannot or is not on the timeline.
#[must_use]
pub fn sound_clip(draft: &Draft, segment_id: &SegmentId) -> Option<bool> {
    draft.tracks.iter().find_map(|track| {
        let segment = track
            .segments
            .iter()
            .find(|segment| &segment.id == segment_id)?;
        let compound = matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Draft(_))
        );
        takes_sound(track).then_some(compound)
    })
}

/// Clip `segment_id`'s sound settings, or `None` when it cannot hold a
/// sound ([`sound_clip`]).
#[must_use]
pub fn clip_sound(draft: &Draft, segment_id: &SegmentId) -> Option<ClipSound> {
    let compound = sound_clip(draft, segment_id)?;
    let segment = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)?;
    Some(ClipSound {
        normalize: segment.normalize.clone(),
        fill: segment.fill_channel,
        voice: segment.voice.clone(),
        takes_voice: !compound,
    })
}

/// The requests that store each clip's `normalize`. A clip that went, or
/// can no longer hold a sound, since it was measured is left out, so the
/// list is empty when all did.
#[must_use]
pub fn normalize_requests(draft: &Draft, clips: &[(SegmentId, Normalize)]) -> Vec<Request> {
    clips
        .iter()
        .filter(|(segment_id, _)| sound_clip(draft, segment_id).is_some())
        .map(|(segment_id, normalize)| Request::SetNormalize {
            segment_id: segment_id.clone(),
            normalize: Some(normalize.clone()),
        })
        .collect()
}

/// The requests that put `voice` on those of `clips` that take one, or
/// with `None` play them as they are. Compound clips and clips that hold
/// no sound are left out.
///
/// # Errors
///
/// [`NO_VOICE_CLIP`] when none of `clips` takes a voice.
pub fn voice_requests(
    draft: &Draft,
    clips: &[SegmentId],
    voice: Option<&VoiceChange>,
) -> Result<Vec<Request>, &'static str> {
    let requests: Vec<Request> = clips
        .iter()
        .filter(|segment_id| sound_clip(draft, segment_id) == Some(false))
        .map(|segment_id| Request::SetVoice {
            segment_id: segment_id.clone(),
            voice: voice.cloned(),
        })
        .collect();
    if requests.is_empty() {
        return Err(NO_VOICE_CLIP);
    }
    Ok(requests)
}

/// Every clip of `draft`'s own tracks that takes a voice, in track order:
/// the Voice changer's Apply to all.
#[must_use]
pub fn voice_clips(draft: &Draft) -> Vec<SegmentId> {
    let materials = draft.materials.by_id();
    draft
        .tracks
        .iter()
        .filter(|track| takes_sound(track))
        .flat_map(|track| &track.segments)
        .filter(|segment| {
            !matches!(
                materials.get(segment.material_id.as_str()),
                Some(MaterialRef::Draft(_))
            )
        })
        .map(|segment| segment.id.clone())
        .collect()
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        MaterialAudio, MaterialDraft, MaterialId, MaterialText, Micros, Segment, TimeRange,
    };
    use cutlass_session::Session;

    use super::*;

    /// Sound `a` on a sound row, compound `group` on the main row, text
    /// `words` on a text row and sound `kept` on a locked sound row.
    fn open() -> Session {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = "main".into();
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("song"),
            path: "/song.wav".to_owned(),
            duration: Micros(5_000_000),
            ..MaterialAudio::default()
        });
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("inner"),
            ..MaterialDraft::default()
        });
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new("title"),
            ..MaterialText::default()
        });
        let mut session = Session::open(draft);
        let place = |track: &str, id: &str, material: &str| Request::Place {
            track_id: track.into(),
            segment: Box::new(Segment::new(id, material, TimeRange::new(0, 1_000_000))),
        };
        let row = |id: &str, kind: TrackType| Request::InsertTrack {
            track_id: id.into(),
            kind,
        };
        session
            .apply(
                0,
                &[
                    row("sound", TrackType::Audio),
                    row("locked", TrackType::Audio),
                    row("text", TrackType::Text),
                    place("sound", "a", "song"),
                    place("locked", "kept", "song"),
                    place("main", "group", "inner"),
                    place("text", "words", "title"),
                    Request::SetTrackAttribute {
                        track_id: "locked".into(),
                        bit: TrackAttribute::LOCK,
                        on: true,
                    },
                ],
            )
            .unwrap();
        session
    }

    #[test]
    fn a_sound_or_picture_row_holds_a_sound_and_a_locked_or_text_row_none() {
        let session = open();
        let draft = session.draft();
        assert_eq!(sound_clip(draft, &"a".into()), Some(false));
        assert_eq!(sound_clip(draft, &"group".into()), Some(true));
        assert_eq!(sound_clip(draft, &"kept".into()), None);
        assert_eq!(sound_clip(draft, &"words".into()), None);
        assert_eq!(sound_clip(draft, &"gone".into()), None);
        assert_eq!(clip_sound(draft, &"words".into()), None);
        let group = clip_sound(draft, &"group".into()).unwrap();
        assert!(!group.takes_voice);
        assert_eq!(voice_clips(draft), [SegmentId::new("a")]);
    }

    #[test]
    fn the_settings_land_as_one_undo_step_and_read_back() {
        let mut session = open();
        let before = session.draft().clone();
        let voice = VoiceChange::new("robot", 0.5);
        let clips = [SegmentId::new("a"), SegmentId::new("group")];
        let mut requests = voice_requests(session.draft(), &clips, Some(&voice)).unwrap();
        // The compound takes no voice; it does take a normalize.
        assert_eq!(requests.len(), 1);
        requests.extend(normalize_requests(
            session.draft(),
            &[
                (SegmentId::new("a"), Normalize::new(-14.0, 3.0)),
                (SegmentId::new("group"), Normalize::new(-14.0, -2.0)),
                (SegmentId::new("gone"), Normalize::new(-14.0, 1.0)),
                (SegmentId::new("kept"), Normalize::new(-14.0, 1.0)),
            ],
        ));
        assert_eq!(requests.len(), 3);
        session.apply(1, &requests).unwrap();
        let sound = clip_sound(session.draft(), &"a".into()).unwrap();
        assert_eq!(sound.voice, Some(voice));
        assert_eq!(sound.normalize, Some(Normalize::new(-14.0, 3.0)));
        assert_eq!(sound.fill, None);
        assert!(sound.takes_voice);
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_voice_on_no_clip_that_takes_one_is_refused() {
        let session = open();
        let draft = session.draft();
        for clips in [
            vec![SegmentId::new("group")],
            vec![SegmentId::new("kept"), SegmentId::new("gone")],
            Vec::new(),
        ] {
            assert_eq!(voice_requests(draft, &clips, None), Err(NO_VOICE_CLIP));
        }
        assert!(normalize_requests(draft, &[]).is_empty());
    }

    #[test]
    fn a_very_long_row_is_gone_through_once_for_its_voices() {
        // Looking each clip up from the start of the row took minutes.
        let mut draft = open().draft().clone();
        let track = draft
            .tracks
            .iter_mut()
            .find(|track| track.segments.iter().any(|clip| clip.id == "a".into()))
            .unwrap();
        track.segments.extend((0..100_000).map(|at| {
            Segment::new(
                format!("c{at}"),
                "song",
                TimeRange::new(10_000_000 + at * 1_000, 1_000),
            )
        }));
        let started = std::time::Instant::now();
        assert_eq!(voice_clips(&draft).len(), 100_001);
        let took = started.elapsed();
        assert!(took < std::time::Duration::from_secs(15), "{took:?}");
    }
}
