//! A clip's sound settings past volume and fades: the normalize gain, the
//! filled side, and the voice. Each is stored on the segment; playback and
//! export play it, and the file is not touched.

use cutlass_model::{
    Draft, FillChannel, MaterialRef, Normalize, Segment, SegmentId, TrackType, VoiceChange,
};

use super::{EditError, ensure_unlocked, locate};

/// The longest voice id a clip stores.
const MAX_VOICE_ID: usize = 64;

/// The clip `segment_id` when it can hold a sound, on an unlocked track.
fn sound_clip<'a>(
    draft: &'a mut Draft,
    segment_id: &SegmentId,
) -> Result<&'a mut Segment, EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    if !matches!(
        track.kind,
        TrackType::Audio | TrackType::Video | TrackType::Mixed
    ) {
        return Err(EditError::SoundTarget);
    }
    Ok(&mut draft.tracks[track_index].segments[segment_index])
}

/// Store the loudness clip `segment_id` was brought to and its gain, or
/// take it off with `None`. A target outside -40 to -5 LUFS or a gain past
/// 30 dB is refused. The gain is the host's measure; this stores it.
pub fn set_normalize(
    draft: &mut Draft,
    segment_id: &SegmentId,
    normalize: Option<&Normalize>,
) -> Result<(), EditError> {
    if normalize.is_some_and(|normalize| !normalize.is_valid()) {
        return Err(EditError::Normalize);
    }
    let segment = sound_clip(draft, segment_id)?;
    segment.normalize = normalize.map(|asked| {
        let mut stored = asked.clone();
        // Keys an older normalize carried stay.
        if let Some(old) = &segment.normalize {
            for (key, value) in &old.rest {
                stored
                    .rest
                    .entry(key.clone())
                    .or_insert_with(|| value.clone());
            }
        }
        stored
    });
    Ok(())
}

/// Play `side` of clip `segment_id` in both ears, or each side where it is
/// with `None`.
pub fn set_fill_channel(
    draft: &mut Draft,
    segment_id: &SegmentId,
    side: Option<FillChannel>,
) -> Result<(), EditError> {
    sound_clip(draft, segment_id)?.fill_channel = side;
    Ok(())
}

/// Change the voice of clip `segment_id` to `voice`, or back to the
/// original with `None`. The id is lower-case letters, digits and `_`, up
/// to 64; an id this build does not know is stored and plays the sound as
/// it is. The amount is 0 to 1. A compound clip is refused: its voice is
/// changed on the clips inside it.
pub fn set_voice(
    draft: &mut Draft,
    segment_id: &SegmentId,
    voice: Option<&VoiceChange>,
) -> Result<(), EditError> {
    if let Some(voice) = voice {
        let named = !voice.id.is_empty()
            && voice.id.len() <= MAX_VOICE_ID
            && voice
                .id
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'_');
        if !named || !(0.0..=1.0).contains(&voice.amount) {
            return Err(EditError::Voice);
        }
    }
    let compound = {
        let (track_index, segment_index) = locate(draft, segment_id)?;
        let segment = &draft.tracks[track_index].segments[segment_index];
        matches!(
            draft.materials.get(segment.material_id.as_str()),
            Some(MaterialRef::Draft(_))
        )
    };
    let segment = sound_clip(draft, segment_id)?;
    if compound && voice.is_some() {
        return Err(EditError::VoiceTarget);
    }
    segment.voice = voice.cloned();
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, FillChannel, MaterialDraft, MaterialId, Normalize, Segment, TimeRange,
        TrackAttribute, TrackId, TrackType, VoiceChange,
    };

    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    fn open(kind: TrackType) -> Session {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.tracks[0].kind = kind;
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "media", TimeRange::new(0, 1_000_000)));
        Session::open(draft)
    }

    fn all_three() -> Vec<Request> {
        vec![
            Request::SetNormalize {
                segment_id: "a".into(),
                normalize: Some(Normalize::new(-14.0, 4.5)),
            },
            Request::SetFillChannel {
                segment_id: "a".into(),
                side: Some(FillChannel::Left),
            },
            Request::SetVoice {
                segment_id: "a".into(),
                voice: Some(VoiceChange::new("church", 0.75)),
            },
        ]
    }

    #[test]
    fn a_sound_clip_takes_its_gain_side_and_voice_as_one_undo_step() {
        let mut session = open(TrackType::Audio);
        let before = session.draft().clone();
        session.apply(0, &all_three()).unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.normalize, Some(Normalize::new(-14.0, 4.5)));
        assert_eq!(segment.fill_channel, Some(FillChannel::Left));
        assert_eq!(segment.voice, Some(VoiceChange::new("church", 0.75)));
        assert_eq!(segment.volume, 1.0);
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
        session.redo().unwrap();

        let off = [
            Request::SetNormalize {
                segment_id: "a".into(),
                normalize: None,
            },
            Request::SetFillChannel {
                segment_id: "a".into(),
                side: None,
            },
            Request::SetVoice {
                segment_id: "a".into(),
                voice: None,
            },
        ];
        session.apply(session.revision(), &off).unwrap();
        assert_eq!(session.draft().tracks, before.tracks);
    }

    #[test]
    fn a_picture_clip_takes_them_and_a_title_or_effect_refuses() {
        for kind in [TrackType::Video, TrackType::Mixed] {
            let mut session = open(kind);
            session.apply(0, &all_three()).unwrap();
        }
        for kind in [TrackType::Text, TrackType::Sticker, TrackType::Effect] {
            let mut session = open(kind);
            let before = session.draft().clone();
            for request in all_three() {
                assert_eq!(
                    session.apply(0, &[request]).unwrap_err(),
                    EditError::SoundTarget
                );
            }
            assert_eq!(session.draft(), &before);
        }
    }

    #[test]
    fn a_bad_gain_voice_lock_or_clip_changes_nothing() {
        let mut session = open(TrackType::Audio);
        let before = session.draft().clone();
        let refused = [
            (
                Request::SetNormalize {
                    segment_id: "a".into(),
                    normalize: Some(Normalize::new(-14.0, f64::NAN)),
                },
                EditError::Normalize,
            ),
            (
                Request::SetNormalize {
                    segment_id: "a".into(),
                    normalize: Some(Normalize::new(3.0, 1.0)),
                },
                EditError::Normalize,
            ),
            (
                Request::SetVoice {
                    segment_id: "a".into(),
                    voice: Some(VoiceChange::new("Deep Voice", 1.0)),
                },
                EditError::Voice,
            ),
            (
                Request::SetVoice {
                    segment_id: "a".into(),
                    voice: Some(VoiceChange::new("", 1.0)),
                },
                EditError::Voice,
            ),
            (
                Request::SetVoice {
                    segment_id: "a".into(),
                    voice: Some(VoiceChange::new("deep", 1.5)),
                },
                EditError::Voice,
            ),
            (
                Request::SetVoice {
                    segment_id: "missing".into(),
                    voice: Some(VoiceChange::new("deep", 1.0)),
                },
                EditError::MissingSegment,
            ),
        ];
        for (request, error) in refused {
            assert_eq!(session.apply(0, &[request]).unwrap_err(), error);
            assert_eq!(session.draft(), &before);
        }
        // One refused request in a combo leaves the others out too.
        let mut combo = all_three();
        combo.push(Request::SetFillChannel {
            segment_id: "missing".into(),
            side: None,
        });
        assert_eq!(
            session.apply(0, &combo).unwrap_err(),
            EditError::MissingSegment
        );
        assert_eq!(session.draft(), &before);

        let mut draft = before.clone();
        draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        let mut locked = Session::open(draft);
        assert_eq!(
            locked.apply(0, &all_three()).unwrap_err(),
            EditError::LockedTrack
        );
    }

    #[test]
    fn a_compound_clip_takes_a_gain_but_not_a_voice() {
        let mut session = open(TrackType::Video);
        let mut draft = session.draft().clone();
        draft.materials.drafts.push(MaterialDraft {
            id: MaterialId::new("media"),
            ..MaterialDraft::default()
        });
        session = Session::open(draft);
        let before = session.draft().clone();
        assert_eq!(
            session.apply(0, &all_three()).unwrap_err(),
            EditError::VoiceTarget
        );
        assert_eq!(session.draft(), &before);
        session.apply(0, &all_three()[..2]).unwrap();
        session
            .apply(
                1,
                &[Request::SetVoice {
                    segment_id: "a".into(),
                    voice: None,
                }],
            )
            .unwrap();
    }

    #[test]
    fn a_new_normalize_keeps_keys_the_old_one_carried() {
        let mut session = open(TrackType::Audio);
        let mut first = Normalize::new(-16.0, 2.0);
        first.rest.insert("later".to_owned(), serde_json::json!(7));
        session
            .apply(
                0,
                &[Request::SetNormalize {
                    segment_id: "a".into(),
                    normalize: Some(first),
                }],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetNormalize {
                    segment_id: "a".into(),
                    normalize: Some(Normalize::new(-14.0, 4.0)),
                }],
            )
            .unwrap();
        let stored = session.draft().tracks[0].segments[0]
            .normalize
            .clone()
            .unwrap();
        assert_eq!(stored.gain_db, 4.0);
        assert_eq!(stored.rest["later"], serde_json::json!(7));
    }

    #[test]
    fn the_requests_read_from_their_json() {
        let request: Request = serde_json::from_value(serde_json::json!({
            "op": "set_voice", "segment_id": "a", "voice": { "id": "deep" }
        }))
        .unwrap();
        assert_eq!(
            request,
            Request::SetVoice {
                segment_id: "a".into(),
                voice: Some(VoiceChange::new("deep", 1.0)),
            }
        );
        let request: Request = serde_json::from_value(serde_json::json!({
            "op": "set_fill_channel", "segment_id": "a", "side": "right"
        }))
        .unwrap();
        assert_eq!(
            request,
            Request::SetFillChannel {
                segment_id: "a".into(),
                side: Some(FillChannel::Right),
            }
        );
        let request: Request = serde_json::from_value(serde_json::json!({
            "op": "set_normalize", "segment_id": "a"
        }))
        .unwrap();
        assert_eq!(
            request,
            Request::SetNormalize {
                segment_id: "a".into(),
                normalize: None,
            }
        );
    }
}
