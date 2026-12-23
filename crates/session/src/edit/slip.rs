//! Slip: the clip keeps its place and length on the timeline and plays
//! another stretch of its media. Its first source frame moves; the source
//! length, the speed and the keys stay, since a key belongs to the clip's
//! moment on the timeline. A picture whose sound was taken off onto its
//! own clip slips that clip by as much, so the two stay in sync.

use cutlass_model::{Draft, MaterialRef, Micros, SegmentId};

use super::extract::sound_for;
use super::{EditError, ensure_unlocked, locate};

pub fn slip(
    draft: &mut Draft,
    segment_id: &SegmentId,
    source_start: Micros,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let segment = &draft.tracks[track_index].segments[segment_index];
    let source = segment
        .source_range
        .clone()
        .ok_or(EditError::NothingToSlip)?;
    let material_id = segment.material_id.clone();
    let delta = source_start
        .0
        .checked_sub(source.start.0)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    let length = media_length(draft, material_id.as_str())?;
    within(source_start.0, source.duration.0, length)?;
    let sounds: Vec<SegmentId> = draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
        .filter(|pair| &pair.owner == segment_id && sound_for(draft, &pair.dependent, &material_id))
        .map(|pair| pair.dependent.clone())
        .collect();
    let mut moves = vec![(track_index, segment_index, source_start)];
    for sound_id in &sounds {
        let (sound_track, sound_index) = locate(draft, sound_id)?;
        ensure_unlocked(draft.tracks[sound_track].attribute)?;
        let sound = &draft.tracks[sound_track].segments[sound_index];
        let Some(range) = sound.source_range.as_ref() else {
            continue;
        };
        let start = range
            .start
            .0
            .checked_add(delta)
            .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
        within(
            start,
            range.duration.0,
            media_length(draft, sound.material_id.as_str())?,
        )?;
        moves.push((sound_track, sound_index, Micros(start)));
    }
    for (track, index, start) in moves {
        if let Some(range) = draft.tracks[track].segments[index].source_range.as_mut() {
            range.start = start;
        }
    }
    Ok(())
}

/// How long the clip's media runs, 0 when the material does not say; a
/// still, a 3D model, a title, an effect or a compound has no stretch to
/// slip.
fn media_length(draft: &Draft, material_id: &str) -> Result<i64, EditError> {
    match draft.materials.get(material_id) {
        Some(MaterialRef::Video(video)) if !video.is_endless() => Ok(video.duration.0),
        Some(MaterialRef::Audio(audio)) => Ok(audio.duration.0),
        _ => Err(EditError::NothingToSlip),
    }
}

/// The slipped stretch starts at or after the media's first frame and,
/// when the media's length is known, ends at or before its last.
fn within(start: i64, duration: i64, length: i64) -> Result<(), EditError> {
    let end = start
        .checked_add(duration)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    if start < 0 || (length > 0 && end > length) {
        return Err(EditError::SourceBounds);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialAudio, MaterialVideo, MetaType, Micros, Segment, TimeRange, TrackType,
    };

    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    /// A clip showing 1 s to 3 s of a 4 s video, at 2 s on the timeline,
    /// with a scale key 0.5 s in; a 4 s photo clip after it.
    fn open() -> Session {
        let mut draft = Draft::empty("D");
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = "main".into();
        draft.materials.videos.push(MaterialVideo {
            id: "v".into(),
            path: "/media/v.mp4".to_owned(),
            duration: Micros(4_000_000),
            has_audio: true,
            ..MaterialVideo::default()
        });
        draft.materials.videos.push(MaterialVideo {
            id: "p".into(),
            kind: MetaType::Photo.as_str().to_owned(),
            duration: Micros(3_000_000),
            ..MaterialVideo::default()
        });
        let mut session = Session::open(draft);
        let mut clip = Segment::new("a", "v", TimeRange::new(2_000_000, 2_000_000));
        clip.source_range = Some(TimeRange::new(1_000_000, 2_000_000));
        let mut photo = Segment::new("still", "p", TimeRange::new(4_000_000, 1_000_000));
        photo.source_range = Some(TimeRange::new(0, 1_000_000));
        session
            .apply(
                0,
                &[
                    Request::Place {
                        track_id: "main".into(),
                        segment: Box::new(clip),
                    },
                    Request::Place {
                        track_id: "main".into(),
                        segment: Box::new(photo),
                    },
                    Request::AddKeyframe {
                        segment_id: "a".into(),
                        offset: Micros(500_000),
                        properties: vec!["KFTypeScaleX".to_owned()],
                    },
                ],
            )
            .unwrap();
        session
    }

    fn slip(id: &str, start: i64) -> Request {
        Request::Slip {
            segment_id: id.into(),
            source_start: Micros(start),
        }
    }

    #[test]
    fn a_slip_moves_only_the_source_start() {
        let mut session = open();
        let before = session.draft().tracks[0].segments[0].clone();
        session.apply(1, &[slip("a", 2_000_000)]).unwrap();
        let after = &session.draft().tracks[0].segments[0];
        assert_eq!(
            after.source_range,
            Some(TimeRange::new(2_000_000, 2_000_000))
        );
        assert_eq!(after.target, before.target, "same place, same length");
        assert!(!before.common_keyframes.is_empty());
        assert_eq!(
            after.common_keyframes, before.common_keyframes,
            "keys stay on the clip's moments"
        );
        session.undo().unwrap();
        assert_eq!(session.draft().tracks[0].segments[0], before);
    }

    #[test]
    fn a_slip_reaches_both_ends_of_the_media_and_no_further() {
        let mut session = open();
        let before = session.draft().clone();
        assert_eq!(
            session.apply(1, &[slip("a", -1)]),
            Err(EditError::SourceBounds)
        );
        assert_eq!(
            session.apply(1, &[slip("a", 2_000_001)]),
            Err(EditError::SourceBounds)
        );
        assert_eq!(session.draft(), &before, "a refused slip leaves the draft");
        session.apply(1, &[slip("a", 0)]).unwrap();
        session.apply(2, &[slip("a", 2_000_000)]).unwrap();
        let source = session.draft().tracks[0].segments[0].source_range.clone();
        assert_eq!(source, Some(TimeRange::new(2_000_000, 2_000_000)));
    }

    #[test]
    fn a_still_a_title_and_a_missing_clip_have_nothing_to_slip() {
        let mut session = open();
        assert_eq!(
            session.apply(1, &[slip("still", 500_000)]),
            Err(EditError::NothingToSlip)
        );
        session
            .apply(
                1,
                &[Request::AddText {
                    track_id: "titles".into(),
                    segment_id: "t".into(),
                    material_id: "t-text".into(),
                    start: Micros(0),
                    duration: Micros(1_000_000),
                    content: "Hi".to_owned(),
                    face: "Inter[opsz,wght].ttf".to_owned(),
                }],
            )
            .unwrap();
        assert_eq!(
            session.apply(2, &[slip("t", 0)]),
            Err(EditError::NothingToSlip)
        );
        assert_eq!(
            session.apply(2, &[slip("gone", 0)]),
            Err(EditError::MissingSegment)
        );
    }

    #[test]
    fn a_locked_lane_refuses_a_slip() {
        let mut session = open();
        session
            .apply(
                1,
                &[Request::SetTrackAttribute {
                    track_id: "main".into(),
                    bit: 4,
                    on: true,
                }],
            )
            .unwrap();
        assert_eq!(
            session.apply(2, &[slip("a", 1_500_000)]),
            Err(EditError::LockedTrack)
        );
    }

    #[test]
    fn the_picture_s_own_sound_slips_with_it_and_other_sound_stays() {
        let mut session = open();
        session
            .apply(
                1,
                &[Request::ExtractAudio {
                    source_id: "a".into(),
                    track_id: "sound".into(),
                    segment_id: "a-sound".into(),
                    material_id: "a-sound-m".into(),
                }],
            )
            .unwrap();
        let mut draft = session.draft().clone();
        draft.materials.audios.push(MaterialAudio {
            id: "song".into(),
            path: "/media/song.mp3".to_owned(),
            duration: Micros(10_000_000),
            ..MaterialAudio::default()
        });
        let mut session = Session::open(draft);
        let mut song = Segment::new("music", "song", TimeRange::new(0, 4_000_000));
        song.source_range = Some(TimeRange::new(0, 4_000_000));
        session
            .apply(
                0,
                &[
                    Request::InsertTrack {
                        track_id: "music-lane".into(),
                        kind: TrackType::Audio,
                    },
                    Request::Place {
                        track_id: "music-lane".into(),
                        segment: Box::new(song),
                    },
                ],
            )
            .unwrap();
        session.apply(1, &[slip("a", 1_750_000)]).unwrap();
        let source = |id: &str| {
            session
                .draft()
                .tracks
                .iter()
                .flat_map(|track| &track.segments)
                .find(|segment| segment.id.as_str() == id)
                .and_then(|segment| segment.source_range.clone())
        };
        assert_eq!(source("a"), Some(TimeRange::new(1_750_000, 2_000_000)));
        assert_eq!(
            source("a-sound"),
            Some(TimeRange::new(1_750_000, 2_000_000))
        );
        assert_eq!(source("music"), Some(TimeRange::new(0, 4_000_000)));
    }
}
