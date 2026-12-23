//! Freeze: a still of one frame put into the timeline at the playhead.
//!
//! The clip is split at the playhead and the still goes between the two
//! pieces, so the clip keeps all of its frames and the timeline grows by the
//! still's length. At a clip's edge the still goes before or after it
//! instead, with no split. Which frame and where come from the evaluator.
//!
//! The still is a photo: the held frame saved as a picture file, which the
//! caller writes first. Its material keeps the freeze as a record of which
//! frame of which file it came from.
//!
//! A 3D model is not made flat: its still is the model again, held at that
//! moment of its animation, so the camera still moves round it. No picture
//! is written for one.

use cutlass_model::{
    Draft, FreezeInfo, MaterialRef, MaterialVideo, MetaType, Micros, SegmentId, TimeRange,
    TrackAttribute, segment_beats, segment_time_mark,
};
use cutlass_session::{ImportedMedium, Request};

/// The picture file a still shows, as stored in the draft.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FreezeImage {
    pub path: String,
    pub width: i32,
    pub height: i32,
}

/// The requests that put a still of `freeze` at `at` for `duration`, as one
/// undo step. `None` when the clip is not on the timeline, `at` is not on
/// it, or `duration` is not positive.
///
/// Later clips on the clip's row move right by `duration`, taking what is
/// linked to them; a packed main row makes that room by itself. The still
/// keeps the clip's look (position, scale, crop, filters) but plays at
/// normal speed with no transition, animation, fade, markers, beats or
/// keyframes. It shows
/// `image`, a new photo in the library that keeps the clip's crop and
/// `freeze` as the record of its frame. A 3D model needs no `image`: its
/// still is a new model of the same file held at `freeze`'s moment. `None`
/// too for other footage with no `image`. `fresh` makes an unused id from a
/// prefix.
pub fn freeze_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    at: Micros,
    freeze: FreezeInfo,
    image: Option<FreezeImage>,
    duration: Micros,
    fresh: &mut dyn FnMut(&str) -> String,
) -> Option<Vec<Request>> {
    if duration.0 <= 0 {
        return None;
    }
    let track = draft.tracks.iter().find(|track| {
        track
            .segments
            .iter()
            .any(|segment| &segment.id == segment_id)
    })?;
    let segment = track
        .segments
        .iter()
        .find(|segment| &segment.id == segment_id)?;
    let start = segment.target.start.0;
    let end = segment.target.end().0;
    if at.0 < start || at.0 > end {
        return None;
    }
    let mut requests = Vec::new();
    let split = start < at.0 && at.0 < end;
    let right_id = split.then(|| SegmentId::new(fresh("clip")));
    if let Some(right_id) = &right_id {
        requests.push(Request::Split {
            segment_id: segment_id.clone(),
            at,
            right_id: right_id.clone(),
        });
    }
    let packed = draft.config.maintrack_adsorb
        && track.is_main()
        && !track.attribute.contains(TrackAttribute::LOCK);
    if !packed {
        // Last first, so no clip moves onto one that has not moved yet.
        let mut later: Vec<(SegmentId, i64)> = track
            .segments
            .iter()
            .filter(|other| other.target.start.0 >= at.0 && &other.id != segment_id)
            .map(|other| (other.id.clone(), other.target.start.0))
            .collect();
        if at.0 == start {
            later.push((segment_id.clone(), start));
        }
        if let Some(right_id) = &right_id {
            later.push((right_id.clone(), at.0));
        }
        later.sort_by_key(|(_, start)| std::cmp::Reverse(*start));
        for (id, start) in later {
            requests.push(Request::Move {
                segment_id: id,
                track_id: track.id.clone(),
                start: Micros(start.checked_add(duration.0)?),
            });
        }
    }
    let Some(MaterialRef::Video(source)) = draft.materials.get(segment.material_id.as_str()) else {
        return None;
    };
    let still_id = SegmentId::new(fresh("freeze"));
    let (from, held) = if source.is_model() {
        let mut model = source.clone();
        model.id = fresh("mat").into();
        // The clip plays the moment it holds, so a later hold can move.
        (freeze.timestamp, model)
    } else {
        let image = image?;
        let mut photo = MaterialVideo::new(fresh("mat"));
        photo.kind = MetaType::Photo.as_str().to_owned();
        photo.path = image.path;
        photo.width = image.width;
        photo.height = image.height;
        photo.duration = MaterialVideo::MAPPING_DURATION.max(duration);
        photo.crop = source.crop;
        photo.crop_ratio.clone_from(&source.crop_ratio);
        photo.crop_scale = source.crop_scale;
        (Micros(0), photo)
    };
    let held = MaterialVideo {
        freeze: Some(freeze),
        ..held
    };
    let mut still = segment.clone();
    still.id = still_id;
    still.material_id = held.id.clone();
    still.target = TimeRange::new(at.0, duration.0);
    still.source_range = Some(TimeRange::new(from.0, duration.0));
    still.speed = 1.0;
    still.reverse = false;
    still.group_id.clear();
    still.common_keyframes.clear();
    still.keyframe_refs.clear();
    // The clip's markers and beats stay with its pieces: the split gives
    // them lists of their own, and the one listed here may be gone.
    let marked: Vec<&str> = [
        segment_time_mark(&draft.materials, segment),
        segment_beats(&draft.materials, segment),
    ]
    .into_iter()
    .flatten()
    .map(|raw| raw.id.as_str())
    .collect();
    still.extra_material_refs.retain(|id| {
        !marked.contains(&id.as_str())
            && !matches!(
                draft.materials.get(id.as_str()),
                Some(
                    MaterialRef::Speed(_)
                        | MaterialRef::Fade(_)
                        | MaterialRef::Transition(_)
                        | MaterialRef::Animations(_)
                )
            )
    });
    requests.push(Request::Import {
        medium: ImportedMedium::Video(Box::new(held)),
    });
    requests.push(Request::Place {
        track_id: track.id.clone(),
        segment: Box::new(still),
    });
    Some(requests)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{MaterialSpeed, MaterialVideo, Segment, TrackId};
    use cutlass_session::Session;

    use super::*;

    /// Main clips "a" 0..2 s and "b" 2..3 s on video "v", magnet as given.
    fn session(magnet: bool) -> Session {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.config.maintrack_adsorb = magnet;
        draft.materials.videos.push(MaterialVideo {
            id: "v".into(),
            path: "/clip.mov".to_owned(),
            duration: Micros(10_000_000),
            ..MaterialVideo::default()
        });
        draft.materials.speeds.push(MaterialSpeed {
            id: "s".into(),
            speed: 1.0,
            ..MaterialSpeed::default()
        });
        for (id, start, duration) in [("a", 0, 2_000_000), ("b", 2_000_000, 1_000_000)] {
            let mut clip = Segment::new(id, "v", TimeRange::new(start, duration));
            clip.source_range = Some(TimeRange::new(0, duration));
            clip.extra_material_refs = vec!["s".into()];
            draft.tracks[0].segments.push(clip);
        }
        Session::open(draft)
    }

    fn held(timestamp: i64) -> FreezeInfo {
        FreezeInfo {
            source_material_id: "v".to_owned(),
            source_material_path: "/clip.mov".to_owned(),
            timestamp: Micros(timestamp),
            ..FreezeInfo::default()
        }
    }

    fn image() -> FreezeImage {
        FreezeImage {
            path: "Resources/freeze.png".to_owned(),
            width: 1920,
            height: 1080,
        }
    }

    fn ids() -> impl FnMut(&str) -> String {
        let mut n = 0;
        move |prefix: &str| {
            n += 1;
            format!("{prefix}{n}")
        }
    }

    /// The split gives the pieces marker lists of their own, so the still
    /// listed one that was gone.
    #[test]
    fn a_still_of_a_marked_clip_has_no_markers() {
        let mut session = session(true);
        let mark = Request::AddTimeMark {
            segment_id: Some("a".into()),
            at: Micros(1_500_000),
            color: "#ff8800".to_owned(),
            material_id: "marks".into(),
        };
        session.apply(0, &[mark]).unwrap();
        let requests = freeze_requests(
            session.draft(),
            &"a".into(),
            Micros(1_000_000),
            held(1_000_000),
            Some(image()),
            Micros(500_000),
            &mut ids(),
        )
        .unwrap();
        session.apply(session.revision(), &requests).unwrap();
        let draft = session.draft();
        for segment in &draft.tracks[0].segments {
            for id in &segment.extra_material_refs {
                assert!(
                    draft.materials.get(id.as_str()).is_some(),
                    "{} lists {id:?}, which is gone",
                    segment.id.as_str()
                );
            }
        }
    }

    /// Each clip on the main row as (id, start, duration, held).
    fn row(session: &Session) -> Vec<(String, i64, i64, bool)> {
        let draft = session.draft();
        draft.tracks[0]
            .segments
            .iter()
            .map(|segment| {
                let held = matches!(
                    draft.materials.get(segment.material_id.as_str()),
                    Some(MaterialRef::Video(video)) if video.freeze.is_some()
                );
                (
                    segment.id.as_str().to_owned(),
                    segment.target.start.0,
                    segment.target.duration.0,
                    held,
                )
            })
            .collect()
    }

    #[test]
    fn a_still_splits_the_clip_and_pushes_later_clips_right() {
        for magnet in [false, true] {
            let mut session = session(magnet);
            let requests = freeze_requests(
                session.draft(),
                &"a".into(),
                Micros(500_000),
                held(500_000),
                Some(image()),
                Micros(3_000_000),
                &mut ids(),
            )
            .unwrap();
            session.apply(0, &requests).unwrap();
            assert_eq!(
                row(&session),
                vec![
                    ("a".to_owned(), 0, 500_000, false),
                    ("freeze2".to_owned(), 500_000, 3_000_000, true),
                    ("clip1".to_owned(), 3_500_000, 1_500_000, false),
                    ("b".to_owned(), 5_000_000, 1_000_000, false),
                ],
                "magnet {magnet}"
            );
            let draft = session.draft();
            let still = &draft.tracks[0].segments[1];
            assert!(still.extra_material_refs.is_empty());
            assert_eq!(still.source_range, Some(TimeRange::new(0, 3_000_000)));
            assert_eq!(still.speed, 1.0);
            let Some(MaterialRef::Video(photo)) = draft.materials.get(still.material_id.as_str())
            else {
                panic!("the still has no picture");
            };
            assert_eq!(photo.kind, "photo");
            assert_eq!(photo.path, "Resources/freeze.png");
            assert_eq!((photo.width, photo.height), (1920, 1080));
            assert_eq!(photo.freeze, Some(held(500_000)));
            let source = &draft.tracks[0].segments[0];
            assert_eq!(source.material_id.as_str(), "v");
            assert!(draft.materials.videos[0].freeze.is_none());
            session.undo().unwrap();
            assert_eq!(session.draft().tracks[0].segments.len(), 2);
            assert_eq!(session.draft().materials.videos.len(), 1);
        }
    }

    #[test]
    fn at_an_edge_the_still_goes_beside_the_clip_unsplit() {
        let mut session = session(false);
        let requests = freeze_requests(
            session.draft(),
            &"a".into(),
            Micros(2_000_000),
            held(1_999_999),
            Some(image()),
            Micros(3_000_000),
            &mut ids(),
        )
        .unwrap();
        session.apply(0, &requests).unwrap();
        assert_eq!(
            row(&session),
            vec![
                ("a".to_owned(), 0, 2_000_000, false),
                ("freeze1".to_owned(), 2_000_000, 3_000_000, true),
                ("b".to_owned(), 5_000_000, 1_000_000, false),
            ]
        );

        let mut session = self::session(false);
        let requests = freeze_requests(
            session.draft(),
            &"a".into(),
            Micros(0),
            held(0),
            Some(image()),
            Micros(1_000_000),
            &mut ids(),
        )
        .unwrap();
        session.apply(0, &requests).unwrap();
        assert_eq!(
            row(&session),
            vec![
                ("freeze1".to_owned(), 0, 1_000_000, true),
                ("a".to_owned(), 1_000_000, 2_000_000, false),
                ("b".to_owned(), 3_000_000, 1_000_000, false),
            ]
        );
    }

    #[test]
    fn a_time_off_the_clip_or_no_length_makes_no_requests() {
        let session = session(false);
        let draft = session.draft();
        for (at, duration) in [(2_500_000, 3_000_000), (500_000, 0)] {
            assert!(
                freeze_requests(
                    draft,
                    &"a".into(),
                    Micros(at),
                    held(0),
                    Some(image()),
                    Micros(duration),
                    &mut ids()
                )
                .is_none()
            );
        }
        assert!(
            freeze_requests(
                draft,
                &"z".into(),
                Micros(0),
                held(0),
                Some(image()),
                Micros(1),
                &mut ids()
            )
            .is_none()
        );
    }

    #[test]
    fn a_model_s_still_is_the_model_held_at_that_moment() {
        let mut draft = Draft::empty("D");
        draft.tracks[0].id = TrackId::new("main");
        let mut car = MaterialVideo::new("car");
        car.kind = MaterialVideo::MODEL.to_owned();
        car.path = "/car.glb".to_owned();
        car.width = 640;
        car.height = 480;
        draft.materials.videos.push(car);
        let mut clip = Segment::new("a", "car", TimeRange::new(0, 4_000_000));
        clip.source_range = Some(TimeRange::new(1_000_000, 4_000_000));
        clip.reverse = true;
        clip.clip.space.on = true;
        clip.clip.space.rotation_y = 30.0;
        clip.model = Some(cutlass_model::ModelLook {
            light: "hard".to_owned(),
            ..cutlass_model::ModelLook::default()
        });
        draft.tracks[0].segments.push(clip);
        let mut session = Session::open(draft);
        let before = session.draft().clone();
        let freeze = FreezeInfo {
            source_material_id: "car".to_owned(),
            source_material_path: "/car.glb".to_owned(),
            timestamp: Micros(3_500_000),
            ..FreezeInfo::default()
        };
        let requests = freeze_requests(
            session.draft(),
            &"a".into(),
            Micros(1_500_000),
            freeze.clone(),
            None,
            Micros(3_000_000),
            &mut ids(),
        )
        .unwrap();
        session.apply(session.revision(), &requests).unwrap();
        let still = &session.draft().tracks[0].segments[1];
        let Some(MaterialRef::Video(held)) =
            session.draft().materials.get(still.material_id.as_str())
        else {
            panic!("the still has no material");
        };
        assert!(held.is_model() && held.id.as_str() != "car");
        assert_eq!((held.path.as_str(), held.width), ("/car.glb", 640));
        assert_eq!(held.freeze.as_ref(), Some(&freeze));
        assert_eq!(still.target, TimeRange::new(1_500_000, 3_000_000));
        assert_eq!(
            still.source_range,
            Some(TimeRange::new(3_500_000, 3_000_000))
        );
        // It stands and is lit as the clip it came from.
        assert!(!still.reverse && still.clip.space.on);
        assert_eq!(still.clip.space.rotation_y, 30.0);
        assert_eq!(still.model.as_ref().unwrap().light, "hard");
        // The two pieces beside it play on.
        assert_eq!(session.draft().tracks[0].segments.len(), 3);
        assert_eq!(
            session.draft().tracks[0].segments[0].material_id,
            "car".into()
        );
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn footage_with_no_picture_of_its_frame_has_no_still() {
        let session = session(false);
        let made = freeze_requests(
            session.draft(),
            &"a".into(),
            Micros(500_000),
            held(500_000),
            None,
            Micros(1_000_000),
            &mut ids(),
        );
        assert!(made.is_none());
    }
}
