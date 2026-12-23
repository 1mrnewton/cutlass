use cutlass_model::{CleanVoice, Draft, MaterialRef, SegmentId};

use super::{EditError, ensure_unlocked, locate};

/// Turn Reduce noise and Enhance voice on or off for the clip's sound,
/// Enhance voice at `enhance` (0 to 100) or off with `None`. Both off
/// plays the clip's file again. The cleaned copy is made apart from the
/// draft. A clip with no sound of its own, a picture or a picture whose
/// sound is its own clip, is refused, as is an intensity out of range.
pub fn set_clean_voice(
    draft: &mut Draft,
    segment_id: &SegmentId,
    reduce_noise: bool,
    enhance: Option<f64>,
) -> Result<(), EditError> {
    if enhance.is_some_and(|value| !(0.0..=CleanVoice::MAX_INTENSITY).contains(&value)) {
        return Err(EditError::CleanVoiceIntensity);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let material_id = &draft.tracks[track_index].segments[segment_index].material_id;
    match draft.materials.get(material_id.as_str()) {
        Some(MaterialRef::Audio(_)) => {}
        Some(MaterialRef::Video(video)) if !video.is_endless() && !video.has_sound_separated => {}
        Some(_) => return Err(EditError::NoSound),
        None => return Err(EditError::MissingMaterial),
    }
    let segment = &mut draft.tracks[track_index].segments[segment_index];
    if !reduce_noise && enhance.is_none() {
        segment.clean_voice = None;
        return Ok(());
    }
    let voice = segment.clean_voice.get_or_insert_with(CleanVoice::default);
    voice.reduce_noise = reduce_noise;
    voice.enhance = enhance;
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        CleanVoice, MaterialVideo, Segment, TimeRange, TrackAttribute, TrackId, TrackType,
    };

    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    /// A session with clip `a` playing `material`: on the main track for a
    /// picture, on a sound track for a sound.
    fn open(material: &str) -> Session {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut photo = MaterialVideo::new("photo");
        photo.kind = "photo".to_owned();
        draft.materials.videos.push(photo);
        for video in &mut draft.materials.videos {
            video.path = "/clip.mp4".to_owned();
        }
        let sound = draft
            .materials
            .audios
            .iter()
            .any(|audio| audio.id.as_str() == material);
        let mut session = Session::open(draft);
        let track = if sound { "sound" } else { "main" };
        let mut requests = Vec::new();
        if sound {
            requests.push(Request::InsertTrack {
                track_id: TrackId::new("sound"),
                kind: TrackType::Audio,
            });
        }
        requests.push(Request::Place {
            track_id: TrackId::new(track),
            segment: Box::new(Segment::new("a", material, TimeRange::new(0, 1_000_000))),
        });
        session.apply(0, &requests).unwrap();
        session
    }

    fn segment(session: &Session) -> &Segment {
        session
            .draft()
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == "a")
            .unwrap()
    }

    fn set(reduce_noise: bool, enhance: Option<f64>) -> Request {
        Request::SetCleanVoice {
            segment_id: "a".into(),
            reduce_noise,
            enhance,
        }
    }

    fn voice(session: &Session) -> Option<&CleanVoice> {
        segment(session).clean_voice.as_ref()
    }

    #[test]
    fn each_tool_turns_on_and_both_off_play_the_file_again_in_one_undo_step() {
        for material in ["media", "tone"] {
            let mut session = open(material);
            session.apply(1, &[set(true, None)]).unwrap();
            assert!(voice(&session).is_some_and(|voice| voice.reduce_noise));
            session.apply(2, &[set(true, Some(75.0))]).unwrap();
            assert_eq!(voice(&session).unwrap().intensity(), Some(75.0));
            session.apply(3, &[set(false, None)]).unwrap();
            assert!(voice(&session).is_none(), "{material}");
            session.undo().unwrap();
            assert_eq!(voice(&session).unwrap().enhance, Some(75.0));
        }
    }

    #[test]
    fn an_intensity_out_of_range_or_a_clip_with_no_sound_changes_nothing() {
        let mut session = open("photo");
        let before = session.draft().clone();
        assert_eq!(
            session.apply(1, &[set(true, None)]),
            Err(EditError::NoSound)
        );
        assert_eq!(session.draft(), &before);
        let mut session = open("media");
        let before = session.draft().clone();
        for bad in [-1.0, 100.5, f64::NAN] {
            assert_eq!(
                session.apply(1, &[set(false, Some(bad))]),
                Err(EditError::CleanVoiceIntensity)
            );
        }
        assert_eq!(session.draft(), &before);
        // A picture whose sound went to its own clip has none to clean.
        session
            .apply(
                1,
                &[Request::ExtractAudio {
                    source_id: "a".into(),
                    track_id: TrackId::new("sound"),
                    segment_id: "s".into(),
                    material_id: "sound".into(),
                }],
            )
            .unwrap();
        assert_eq!(
            session.apply(2, &[set(true, None)]),
            Err(EditError::NoSound)
        );
        let missing = Request::SetCleanVoice {
            segment_id: "nowhere".into(),
            reduce_noise: true,
            enhance: None,
        };
        assert!(session.apply(2, &[missing]).is_err());
    }

    #[test]
    fn a_locked_clip_keeps_its_sound() {
        let mut session = open("tone");
        session
            .apply(
                1,
                &[Request::SetTrackAttribute {
                    track_id: TrackId::new("sound"),
                    bit: TrackAttribute::LOCK,
                    on: true,
                }],
            )
            .unwrap();
        assert_eq!(
            session.apply(2, &[set(true, None)]),
            Err(EditError::LockedTrack)
        );
    }
}
