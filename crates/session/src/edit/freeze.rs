use cutlass_model::{Draft, FreezeInfo, MaterialRef, MaterialVideo, Micros, SegmentId};

use super::locate;
use super::{EditError, ensure_unlocked};

/// The time a freeze at `at` holds on the clip at `track_index`,
/// `segment_index`: `at` when the clip plays it, and the nearest end of
/// what it plays when `at` is under half a frame outside, since a time
/// even a little outside draws nothing. Farther out is refused. A photo
/// is one frame, and its freeze only says where that frame came from.
fn held_time(
    draft: &Draft,
    track_index: usize,
    segment_index: usize,
    at: Micros,
) -> Result<Micros, EditError> {
    let segment = &draft.tracks[track_index].segments[segment_index];
    let photo = matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Video(video)) if video.kind == cutlass_model::MetaType::Photo.as_str() && !video.is_model()
    );
    let Some(source) = segment.source_range.as_ref().filter(|_| !photo) else {
        return Ok(at);
    };
    let (from, to) = (source.start, source.end());
    let near = Micros(at.0.min(to.0).max(from.0));
    let past = i64::try_from(at.0.abs_diff(near.0)).unwrap_or(i64::MAX);
    if past > 0 && !super::under_half_a_frame(draft, past) {
        return Err(EditError::FreezeRange {
            clip: segment.id.clone(),
            at,
            from,
            to,
        });
    }
    Ok(near)
}

/// Store a freeze mapping on the video material. This does not seek.
pub fn set_freeze(
    draft: &mut Draft,
    segment_id: &SegmentId,
    freeze: Option<FreezeInfo>,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let freeze = match freeze {
        Some(freeze) => Some(FreezeInfo {
            timestamp: held_time(draft, track_index, segment_index, freeze.timestamp)?,
            ..freeze
        }),
        None => None,
    };
    let material_id = draft.tracks[track_index].segments[segment_index]
        .material_id
        .clone();
    // Any other material would get a video of its id beside it.
    if freeze.is_some()
        && draft
            .materials
            .get(material_id.as_str())
            .is_some_and(|material| !matches!(material, MaterialRef::Video(_)))
    {
        return Err(EditError::NotVideo);
    }
    let material_id = super::own::own(draft, track_index, segment_index, &material_id)?;
    let exists = draft
        .materials
        .videos
        .iter()
        .any(|video| video.id == material_id);
    if freeze.is_some() && !exists && material_id.is_empty() {
        return Err(EditError::MissingMaterial);
    }
    if exists {
        let Some(video) = draft
            .materials
            .videos
            .iter_mut()
            .find(|video| video.id == material_id)
        else {
            return Err(EditError::MissingMaterial);
        };
        video.freeze = freeze;
        return Ok(());
    }
    if let Some(freeze) = freeze {
        draft.materials.videos.push(MaterialVideo {
            id: material_id,
            freeze: Some(freeze),
            ..MaterialVideo::default()
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{FreezeInfo, Micros, Segment, TimeRange, TrackId};

    use crate::edit::EditError;
    use crate::request::Request;
    use crate::session::Session;

    #[test]
    fn a_freeze_is_stored_on_the_video_and_the_ranges_stay() {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut session = Session::open(draft);
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(20, 1_000_000));
        segment.volume = 0.4;
        segment.reverse = false;
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: TrackId::new("main"),
                    segment: Box::new(segment),
                }],
            )
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetFreeze {
                    segment_id: "a".into(),
                    freeze: Some(FreezeInfo {
                        source_material_id: "src".to_owned(),
                        source_material_path: "clip".to_owned(),
                        reverse_material_path: String::new(),
                        timestamp: Micros(1500),
                        ..FreezeInfo::default()
                    }),
                }],
            )
            .unwrap();
        let segment = &session.draft().tracks[0].segments[0];
        assert_eq!(segment.target, TimeRange::new(0, 1_000_000));
        assert_eq!(segment.source_range, Some(TimeRange::new(20, 1_000_000)));
        assert_eq!(segment.volume, 0.4);
        assert!(!segment.reverse);
        let freeze = session.draft().materials.videos[0].freeze.clone().unwrap();
        assert_eq!(freeze.timestamp, Micros(1500));
        assert_eq!(freeze.source_material_id, "src");
        let before = session.draft().clone();
        let error = session
            .apply(
                2,
                &[
                    Request::SetFreeze {
                        segment_id: "a".into(),
                        freeze: None,
                    },
                    Request::SetFreeze {
                        segment_id: "missing".into(),
                        freeze: None,
                    },
                ],
            )
            .unwrap_err();
        assert_eq!(error, EditError::MissingSegment);
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn a_freeze_outside_what_the_clip_plays_is_refused_with_the_range() {
        let mut draft = crate::edit::test_draft("D");
        let mut segment = Segment::new("a", "media", TimeRange::new(0, 1_000_000));
        segment.source_range = Some(TimeRange::new(1_000_000, 1_000_000));
        draft.tracks[0].segments.push(segment);
        let hold = |at: i64| Request::SetFreeze {
            segment_id: "a".into(),
            freeze: Some(FreezeInfo {
                timestamp: Micros(at),
                ..FreezeInfo::default()
            }),
        };
        let held = |draft: &cutlass_model::Draft, at: i64| {
            let mut session = Session::open(draft.clone());
            session.apply(0, &[hold(at)]).map(|_| {
                let draft = session.draft();
                let id = &draft.tracks[0].segments[0].material_id;
                let video = draft.materials.videos.iter().find(|video| &video.id == id);
                video.unwrap().freeze.as_ref().unwrap().timestamp.0
            })
        };
        // Half a frame at 30 a second is 16666.7 microseconds.
        for (at, kept) in [
            (1_500_000, 1_500_000),
            (983_334, 1_000_000),
            (2_016_666, 2_000_000),
        ] {
            assert_eq!(held(&draft, at), Ok(kept));
        }
        for at in [0, 983_333, 2_016_667, 3_000_000, i64::MIN, i64::MAX] {
            assert_eq!(
                held(&draft, at),
                Err(EditError::FreezeRange {
                    clip: "a".into(),
                    at: Micros(at),
                    from: Micros(1_000_000),
                    to: Micros(2_000_000),
                })
            );
        }
        let said = held(&draft, 3_000_000).unwrap_err().to_string();
        assert!(said.contains("clip \"a\"") && said.contains("1000000 to 2000000"));
        // A freeze saved outside its range before opens, and can be taken
        // off or put right.
        let video = &mut draft.materials.videos;
        let media = video.iter_mut().find(|video| video.id.as_str() == "media");
        media.unwrap().freeze = Some(FreezeInfo {
            timestamp: Micros(9_000_000),
            ..FreezeInfo::default()
        });
        assert_eq!(held(&draft, 1_200_000), Ok(1_200_000));
        let off = Request::SetFreeze {
            segment_id: "a".into(),
            freeze: None,
        };
        let mut session = Session::open(draft.clone());
        session.apply(0, &[off]).unwrap();
        // A photo keeps the frame it was saved from as a record.
        for video in &mut draft.materials.videos {
            video.kind = "photo".to_owned();
        }
        assert_eq!(held(&draft, 9_000_000), Ok(9_000_000));
    }

    #[test]
    fn a_freeze_on_shared_media_holds_only_that_clip() {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut session = Session::open(draft);
        let place = |id: &str, start: i64| Request::Place {
            track_id: TrackId::new("main"),
            segment: Box::new(Segment::new(id, "media", TimeRange::new(start, 1_000_000))),
        };
        session
            .apply(0, &[place("a", 0), place("b", 1_000_000)])
            .unwrap();
        session
            .apply(
                1,
                &[Request::SetFreeze {
                    segment_id: "a".into(),
                    freeze: Some(FreezeInfo::default()),
                }],
            )
            .unwrap();
        let draft = session.draft();
        let material_of = |id: &str| {
            let segment = draft.tracks[0]
                .segments
                .iter()
                .find(|segment| segment.id.as_str() == id)
                .unwrap();
            draft
                .materials
                .videos
                .iter()
                .find(|video| video.id == segment.material_id)
                .unwrap()
        };
        assert!(material_of("a").freeze.is_some());
        assert!(material_of("b").freeze.is_none());
        assert_ne!(material_of("a").id, material_of("b").id);
    }
}
