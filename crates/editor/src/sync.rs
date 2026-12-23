//! Sync video and audio: which of the picked clips are lined up by their
//! sound, and the requests that move them once the sound has been matched.
//!
//! One picture clip stays where it is. Every other picked clip moves so its
//! sound falls on the same sound in that clip, or its timecode on the same
//! timecode. Finding where that is, is `cutlass_speech::line_up`; a screen
//! hands the shifts it found to [`sync_requests`], and the clips that are
//! then in sync to [`mute_camera_requests`] when the camera's own sound is
//! not wanted beside the recorder's.

use cutlass_model::{Draft, MaterialRef, Micros, Segment, SegmentId, Track, TrackId, TrackType};
use cutlass_session::{Request, TrimEdge};

/// The clips a sync works on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncPlan {
    /// The picture clip that stays where it is.
    pub reference: SegmentId,
    /// The clips lined up to it, in timeline order.
    pub others: Vec<SegmentId>,
}

/// Why the picked clips cannot be synced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SyncMiss {
    /// Fewer than two of the picked clips have sound that can be matched.
    TooFew,
    /// None of them is a picture clip for the others to follow.
    NoPicture,
}

impl std::fmt::Display for SyncMiss {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::TooFew => "pick a video clip and the sound that goes with it",
            Self::NoPicture => "one of the clips must be a video for the others to follow",
        })
    }
}

impl std::error::Error for SyncMiss {}

impl SyncPlan {
    /// Whether a sound clip is among the clips, so the videos' own sound
    /// can be muted for it.
    #[must_use]
    pub fn has_recorder(&self, draft: &Draft) -> bool {
        self.others.iter().any(|id| is_recorder(draft, id))
    }
}

/// Whether clip `id` is on a sound lane.
fn is_recorder(draft: &Draft, id: &SegmentId) -> bool {
    draft.tracks.iter().any(|track| {
        track.kind == TrackType::Audio && track.segments.iter().any(|segment| segment.id == *id)
    })
}

/// The requests that mute the video clips among `synced`, the clips that
/// play in sync, so only the recorder is heard. None when there is no
/// sound clip among them: muting would leave them silent.
#[must_use]
pub fn mute_camera_requests(draft: &Draft, synced: &[SegmentId]) -> Vec<Request> {
    if !synced.iter().any(|id| is_recorder(draft, id)) {
        return Vec::new();
    }
    draft
        .tracks
        .iter()
        .filter(|track| track.kind == TrackType::Video)
        .flat_map(|track| &track.segments)
        .filter(|segment| synced.contains(&segment.id))
        .filter(|segment| segment.volume != 0.0 || crate::isolate::keys_volume(segment))
        .flat_map(crate::isolate::silence_requests)
        .collect()
}

/// A clip whose sound can be matched: a movie or a sound file, playing
/// forwards at its own speed. A clip slowed, sped up or reversed plays its
/// sound at another pace, and its shift would not be one number.
fn matchable(draft: &Draft, track: &Track, segment: &Segment) -> bool {
    let media = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => !video.path.is_empty(),
        Some(MaterialRef::Audio(audio)) => !audio.path.is_empty(),
        _ => false,
    };
    media
        && matches!(track.kind, TrackType::Video | TrackType::Audio)
        && !segment.reverse
        && (segment.speed - 1.0).abs() < 1.0e-9
        && segment.target.duration.0 > 0
}

/// The clips of `selection` a sync works on: the picture clip that stays,
/// which is the earliest on the main track, else the earliest picture
/// clip, and the rest.
pub fn sync_plan(draft: &Draft, selection: &[SegmentId]) -> Result<SyncPlan, SyncMiss> {
    let mut picked: Vec<(&Track, &Segment)> = draft
        .tracks
        .iter()
        .flat_map(|track| track.segments.iter().map(move |segment| (track, segment)))
        .filter(|(track, segment)| {
            selection.contains(&segment.id) && matchable(draft, track, segment)
        })
        .collect();
    if picked.len() < 2 {
        return Err(SyncMiss::TooFew);
    }
    picked.sort_by_key(|(_, segment)| segment.target.start);
    let reference = picked
        .iter()
        .filter(|(track, _)| track.kind == TrackType::Video)
        .min_by_key(|(track, segment)| (!track.is_main(), segment.target.start))
        .map(|(_, segment)| segment.id.clone())
        .ok_or(SyncMiss::NoPicture)?;
    let others = picked
        .iter()
        .map(|(_, segment)| segment.id.clone())
        .filter(|id| *id != reference)
        .collect();
    Ok(SyncPlan { reference, others })
}

/// The clip of `ids` that stays where it is while the others move to it:
/// the earliest picture on the main track, else the earliest picture, else
/// the earliest sound. `None` when none of them is on the timeline.
#[must_use]
pub fn staying_clip(draft: &Draft, ids: &[SegmentId]) -> Option<SegmentId> {
    draft
        .tracks
        .iter()
        .flat_map(|track| track.segments.iter().map(move |segment| (track, segment)))
        .filter(|(_, segment)| ids.contains(&segment.id))
        .min_by_key(|(track, segment)| {
            let sound = track.kind == TrackType::Audio;
            (sound, !track.is_main(), segment.target.start)
        })
        .map(|(_, segment)| segment.id.clone())
}

/// What lines clips up to one that stays. See [`sync_requests`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SyncMoves {
    /// The moves, and the trims and new lanes they need: one undo step.
    pub requests: Vec<Request>,
    /// The clips that stay where they are, as none of them would play
    /// after the timeline starts.
    pub left: Vec<SegmentId>,
    /// The clips that start before the timeline does, with how much of
    /// their beginning is cut off for it, in microseconds.
    pub trimmed: Vec<(SegmentId, i64)>,
}

/// Whether clips are linked to follow clip `id`, such as captions heard
/// from it or its own extracted sound.
fn owns_links(draft: &Draft, id: &SegmentId) -> bool {
    draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
        .any(|pair| pair.owner == *id)
}

/// An id no clip has, for what is left of clip `id`.
fn unused_id(draft: &Draft, id: &SegmentId) -> SegmentId {
    let taken = |id: &SegmentId| {
        let mut clips = draft.tracks.iter().flat_map(|track| &track.segments);
        clips.any(|segment| segment.id == *id)
    };
    let mut next = SegmentId::new(format!("{id}-rest"));
    let mut n = 2;
    while taken(&next) {
        next = SegmentId::new(format!("{id}-rest-{n}"));
        n += 1;
    }
    next
}

/// The requests that line clips up to `reference`, as one undo step.
///
///
/// `shifts` gives, for each clip, how long after the reference's start its
/// own start belongs, in microseconds; negative is before. A clip stays on
/// its lane when the lane is free there. Otherwise, and for a clip on the
/// main track while the magnet would take it back, a lane of its kind
/// opens for it, named by `fresh`. `reference` never moves, so a recorder
/// that was started before it can belong before the timeline's start: the
/// part there is trimmed off, and the rest plays from the start. A clip
/// others are linked to is cut there instead, and what is left of it has an
/// id of its own, so a request that names it goes before these.
pub fn sync_requests(
    draft: &Draft,
    reference: &SegmentId,
    shifts: &[(SegmentId, i64)],
    mut fresh: impl FnMut() -> TrackId,
) -> SyncMoves {
    let find = |id: &SegmentId| {
        draft
            .tracks
            .iter()
            .flat_map(|track| track.segments.iter().map(move |segment| (track, segment)))
            .find(|(_, segment)| segment.id == *id)
    };
    let Some((_, anchor)) = find(reference) else {
        return SyncMoves {
            left: shifts.iter().map(|(id, _)| id.clone()).collect(),
            ..SyncMoves::default()
        };
    };
    // Where every clip sits as the moves are planned: lane, id, start, end.
    let mut placed: Vec<(TrackId, SegmentId, i64, i64)> = draft
        .tracks
        .iter()
        .flat_map(|track| {
            track.segments.iter().map(|segment| {
                (
                    track.id.clone(),
                    segment.id.clone(),
                    segment.target.start.0,
                    segment
                        .target
                        .start
                        .0
                        .saturating_add(segment.target.duration.0),
                )
            })
        })
        .collect();
    let mut requests = Vec::new();
    let mut left = Vec::new();
    let mut trimmed = Vec::new();
    for (id, shift) in shifts {
        let Some((track, segment)) = find(id) else {
            left.push(id.clone());
            continue;
        };
        let start = anchor.target.start.0.saturating_add(*shift);
        let end = start.saturating_add(segment.target.duration.0);
        if end <= 0 {
            left.push(id.clone());
            continue;
        }
        let mut plays = id.clone();
        if start < 0 {
            let early = start.saturating_neg();
            let time = Micros(segment.target.start.0.saturating_add(early));
            if owns_links(draft, id) {
                // A trimmed start pushes linked clips along with it. A cut
                // leaves each with the piece it plays under, and the first
                // piece goes with what was only under that.
                let rest = unused_id(draft, id);
                requests.push(Request::Split {
                    segment_id: id.clone(),
                    at: time,
                    right_id: rest.clone(),
                });
                requests.push(Request::Remove {
                    segment_id: id.clone(),
                });
                plays = rest;
            } else {
                requests.push(Request::Trim {
                    segment_id: id.clone(),
                    edge: TrimEdge::Start,
                    time,
                });
            }
            trimmed.push((id.clone(), early));
        }
        let start = start.max(0);
        if start == segment.target.start.0 && end == segment.target.end().0 {
            continue;
        }
        let packed = track.is_main() && draft.config.maintrack_adsorb;
        let clear = !placed.iter().any(|(lane, other, from, to)| {
            *lane == track.id && other != id && start < *to && *from < end
        });
        let track_id = if clear && !packed {
            track.id.clone()
        } else {
            let track_id = fresh();
            requests.push(Request::InsertTrack {
                track_id: track_id.clone(),
                kind: track.kind.clone(),
            });
            track_id
        };
        if let Some(entry) = placed.iter_mut().find(|(_, other, _, _)| other == id) {
            *entry = (track_id.clone(), id.clone(), start, end);
        }
        requests.push(Request::Move {
            segment_id: plays,
            track_id,
            start: Micros(start),
        });
    }
    SyncMoves {
        requests,
        left,
        trimmed,
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{MaterialAudio, MaterialId, MaterialVideo, TimeRange};
    use cutlass_session::Session;

    use super::*;

    fn ids(names: &[&str]) -> Vec<SegmentId> {
        names.iter().map(|name| SegmentId::new(*name)).collect()
    }

    /// A camera clip on the main track from two seconds, a second camera
    /// above it, and two recorder clips on one sound lane.
    fn draft() -> Draft {
        let mut draft = Draft::empty("D");
        draft.config.maintrack_adsorb = false;
        for id in ["cam", "cam2"] {
            draft.materials.videos.push(MaterialVideo {
                id: MaterialId::new(id),
                path: format!("/m/{id}.mov"),
                duration: Micros(60_000_000),
                ..MaterialVideo::default()
            });
        }
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("rec"),
            path: "/m/rec.wav".to_owned(),
            duration: Micros(60_000_000),
            ..MaterialAudio::default()
        });
        draft.tracks[0].segments.push(Segment::new(
            "video",
            "cam",
            TimeRange::new(2_000_000, 10_000_000),
        ));
        let mut above = Track::main("above");
        above.flag = cutlass_model::TrackFlag::SubVideo;
        above
            .segments
            .push(Segment::new("second", "cam2", TimeRange::new(0, 4_000_000)));
        draft.tracks.push(above);
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound
            .segments
            .push(Segment::new("take", "rec", TimeRange::new(0, 5_000_000)));
        sound.segments.push(Segment::new(
            "next",
            "rec",
            TimeRange::new(20_000_000, 5_000_000),
        ));
        draft.tracks.push(sound);
        draft
    }

    #[test]
    fn the_main_track_video_stays_and_the_rest_follow() {
        let draft = draft();
        let plan = sync_plan(&draft, &ids(&["take", "second", "video", "next"])).unwrap();
        assert_eq!(plan.reference, SegmentId::new("video"));
        assert_eq!(plan.others, ids(&["second", "take", "next"]));
        // Without the main clip, the earliest picture clip stays.
        let plan = sync_plan(&draft, &ids(&["take", "second"])).unwrap();
        assert_eq!(plan.reference, SegmentId::new("second"));
        assert_eq!(plan.others, ids(&["take"]));
    }

    #[test]
    fn a_picture_stays_before_a_sound_and_the_main_track_before_another() {
        let draft = draft();
        let stays = |names: &[&str]| staying_clip(&draft, &ids(names));
        assert_eq!(
            stays(&["take", "second", "video"]),
            Some(SegmentId::new("video"))
        );
        assert_eq!(stays(&["take", "second"]), Some(SegmentId::new("second")));
        assert_eq!(stays(&["next", "take"]), Some(SegmentId::new("take")));
        assert_eq!(stays(&["gone"]), None);
    }

    #[test]
    fn too_few_clips_no_picture_and_clips_off_their_pace_are_refused() {
        let mut draft = draft();
        assert_eq!(sync_plan(&draft, &[]), Err(SyncMiss::TooFew));
        assert_eq!(sync_plan(&draft, &ids(&["video"])), Err(SyncMiss::TooFew));
        assert_eq!(
            sync_plan(&draft, &ids(&["video", "gone"])),
            Err(SyncMiss::TooFew)
        );
        assert_eq!(
            sync_plan(&draft, &ids(&["take", "next"])),
            Err(SyncMiss::NoPicture)
        );
        // A clip at another speed, or reversed, is not matched.
        draft.tracks[2].segments[0].speed = 2.0;
        assert_eq!(
            sync_plan(&draft, &ids(&["video", "take"])),
            Err(SyncMiss::TooFew)
        );
        draft.tracks[2].segments[0].speed = 1.0;
        draft.tracks[2].segments[0].reverse = true;
        assert_eq!(
            sync_plan(&draft, &ids(&["video", "take"])),
            Err(SyncMiss::TooFew)
        );
        // A title among the picked clips is passed over.
        let mut text = Track::main("text");
        text.kind = TrackType::Text;
        text.segments
            .push(Segment::new("title", "none", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(text);
        assert_eq!(
            sync_plan(&draft, &ids(&["video", "title"])),
            Err(SyncMiss::TooFew)
        );
        assert!(!SyncMiss::TooFew.to_string().is_empty());
        assert!(!SyncMiss::NoPicture.to_string().is_empty());
    }

    #[test]
    fn clips_move_to_their_shift_and_take_a_new_lane_when_theirs_is_taken() {
        let draft = draft();
        let mut made = 0;
        let mut fresh = || {
            made += 1;
            TrackId::new(format!("new-{made}"))
        };
        let reference = SegmentId::new("video");
        // "take" belongs 1.5 s after the video starts; "next" belongs half a
        // second later still, over where "take" then is; all of "second"
        // belongs before the timeline starts.
        let shifts = [
            (SegmentId::new("take"), 1_500_000),
            (SegmentId::new("next"), 2_000_000),
            (SegmentId::new("second"), -6_000_000),
            (SegmentId::new("gone"), 0),
        ];
        let SyncMoves {
            requests,
            left,
            trimmed,
        } = sync_requests(&draft, &reference, &shifts, &mut fresh);
        assert_eq!(left, ids(&["second", "gone"]));
        assert!(trimmed.is_empty());
        let mut session = Session::open(draft.clone());
        session.apply(0, &requests).unwrap();
        let after = session.draft();
        let at = |id: &str| {
            after
                .tracks
                .iter()
                .flat_map(|track| track.segments.iter().map(move |segment| (track, segment)))
                .find(|(_, segment)| segment.id.as_str() == id)
                .map(|(track, segment)| (track.id.as_str().to_owned(), segment.target.start.0))
                .unwrap()
        };
        assert_eq!(at("video"), ("main".to_owned(), 2_000_000));
        assert_eq!(at("take"), ("sound".to_owned(), 3_500_000));
        assert_eq!(at("next"), ("new-1".to_owned(), 4_000_000));
        assert_eq!(at("second"), ("above".to_owned(), 0));
        let lane = after
            .tracks
            .iter()
            .find(|track| track.id.as_str() == "new-1")
            .unwrap();
        assert_eq!(lane.kind, TrackType::Audio);
        // One undo puts every clip back.
        session.undo().unwrap();
        assert_eq!(session.draft().tracks, draft.tracks);

        // A clip already in place asks for nothing, and an unknown
        // reference moves nothing.
        let moves = sync_requests(
            &draft,
            &reference,
            &[(SegmentId::new("take"), -2_000_000)],
            &mut fresh,
        );
        assert_eq!(moves, SyncMoves::default());
        let SyncMoves { requests, left, .. } = sync_requests(
            &draft,
            &SegmentId::new("gone"),
            &[(SegmentId::new("take"), 0)],
            &mut fresh,
        );
        assert!(requests.is_empty());
        assert_eq!(left, ids(&["take"]));
    }

    #[test]
    fn a_clip_started_before_the_timeline_loses_its_head_and_keeps_its_place() {
        for magnet in [false, true] {
            let mut draft = draft();
            draft.config.maintrack_adsorb = magnet;
            draft.tracks[0].segments[0].target.start = Micros(0);
            let take = &mut draft.tracks[2].segments[0];
            take.target.start = Micros(7_000_000);
            take.source_range = Some(TimeRange::new(1_000_000, 5_000_000));
            // The recorder ran 3 s before the camera, and one ended before
            // the camera began.
            let shifts = [
                (SegmentId::new("take"), -3_000_000),
                (SegmentId::new("next"), -5_000_000),
            ];
            let moves = sync_requests(&draft, &SegmentId::new("video"), &shifts, || {
                TrackId::new("new")
            });
            assert_eq!(moves.trimmed, [(SegmentId::new("take"), 3_000_000)]);
            assert_eq!(moves.left, ids(&["next"]));
            let mut session = Session::open(draft.clone());
            session.apply(0, &moves.requests).unwrap();
            let after = session.draft();
            assert_eq!(after.tracks[0], draft.tracks[0], "the video stays");
            let take = &after.tracks[2].segments[0];
            assert_eq!(take.id, SegmentId::new("take"));
            assert_eq!(take.target, TimeRange::new(0, 2_000_000));
            assert_eq!(
                take.source_range,
                Some(TimeRange::new(4_000_000, 2_000_000))
            );
            session.undo().unwrap();
            assert_eq!(session.draft().tracks, draft.tracks);
        }
    }

    #[test]
    fn what_follows_a_clip_started_too_early_stays_in_step_with_it() {
        let mut draft = draft();
        draft.tracks[0].segments[0].target.start = Micros(0);
        let camera = &mut draft.tracks[1].segments[0];
        camera.target = TimeRange::new(1_000_000, 8_000_000);
        camera.source_range = Some(TimeRange::new(0, 8_000_000));
        let mut session = Session::open(draft);
        let words = |text: &str, start: i64| Request::AddCaption {
            source_id: "second".into(),
            track_id: "words".into(),
            segment_id: text.into(),
            material_id: format!("m-{text}").as_str().into(),
            words: cutlass_model::WordColumns {
                text: vec![text.to_owned()],
                start_time: vec![0],
                end_time: vec![500],
                ..Default::default()
            },
            span: Some(Box::new(TimeRange::new(start, 500_000))),
            face: String::new(),
            heard: None,
        };
        let given = [
            Request::ExtractAudio {
                source_id: "second".into(),
                track_id: "own".into(),
                segment_id: "second-sound".into(),
                material_id: "m-second-sound".into(),
            },
            // One second and five seconds into the camera's file.
            words("early", 2_000_000),
            words("late", 6_000_000),
        ];
        session.apply(0, &given).unwrap();
        let before = session.draft().clone();
        // The camera ran 3 s before the one that stays.
        let moves = sync_requests(
            &before,
            &SegmentId::new("video"),
            &[(SegmentId::new("second"), -3_000_000)],
            || TrackId::new("new"),
        );
        assert_eq!(moves.trimmed, [(SegmentId::new("second"), 3_000_000)]);
        session.apply(1, &moves.requests).unwrap();
        let clips: Vec<&Segment> = (session.draft().tracks.iter())
            .flat_map(|track| &track.segments)
            .collect();
        let source = Some(TimeRange::new(3_000_000, 5_000_000));
        let picture = clips.iter().find(|clip| clip.id.as_str() == "second-rest");
        let sound = (clips.iter()).find(|clip| clip.material_id.as_str() == "m-second-sound");
        for clip in [picture, sound] {
            let clip = clip.expect("what is left of the clip");
            assert_eq!(clip.target, TimeRange::new(0, 5_000_000), "{}", clip.id);
            assert_eq!(clip.source_range, source, "{}", clip.id);
        }
        let caption = |id: &str| clips.iter().find(|clip| clip.id.as_str() == id);
        assert!(caption("early").is_none());
        assert_eq!(caption("late").unwrap().target.start, Micros(2_000_000));
        session.undo().unwrap();
        assert_eq!(session.draft(), &before);
    }

    #[test]
    fn the_cameras_are_muted_only_beside_a_recorder() {
        let mut draft = draft();
        let plan = sync_plan(&draft, &ids(&["take", "second", "video"])).unwrap();
        assert!(plan.has_recorder(&draft));
        let plan = sync_plan(&draft, &ids(&["second", "video"])).unwrap();
        assert!(!plan.has_recorder(&draft));
        assert!(mute_camera_requests(&draft, &ids(&["second", "video"])).is_empty());
        assert!(mute_camera_requests(&draft, &ids(&["take"])).is_empty());

        // A volume key would play over the muted volume. Other keys stay.
        let keys = |property: &str| cutlass_model::CommonKeyframeGroup {
            property_type: property.to_owned(),
            ..cutlass_model::CommonKeyframeGroup::default()
        };
        draft.tracks[0].segments[0].common_keyframes =
            vec![keys(cutlass_model::VOLUME_KEY), keys("KFTypeAlpha")];
        let requests = mute_camera_requests(&draft, &ids(&["take", "video"]));
        let mut session = Session::open(draft.clone());
        session.apply(0, &requests).unwrap();
        let after = session.draft();
        let video = &after.tracks[0].segments[0];
        assert_eq!(video.volume, 0.0);
        assert_eq!(video.common_keyframes, [keys("KFTypeAlpha")]);
        // The camera that is not in sync and the recorder are still heard.
        assert_eq!(after.tracks[1], draft.tracks[1]);
        assert_eq!(after.tracks[2], draft.tracks[2]);
        // A camera muted already asks for nothing more.
        assert!(mute_camera_requests(after, &ids(&["take", "video"])).is_empty());
    }

    #[test]
    fn a_clip_on_the_packed_main_track_moves_to_a_lane_of_its_own() {
        let mut draft = draft();
        draft.config.maintrack_adsorb = true;
        draft.tracks[0].segments[0].target.start = Micros(0);
        draft.tracks[0].segments.push(Segment::new(
            "b-roll",
            "cam2",
            TimeRange::new(10_000_000, 4_000_000),
        ));
        let SyncMoves { requests, left, .. } = sync_requests(
            &draft,
            &SegmentId::new("video"),
            &[(SegmentId::new("b-roll"), 3_000_000)],
            || TrackId::new("new"),
        );
        assert!(left.is_empty());
        assert_eq!(
            requests,
            [
                Request::InsertTrack {
                    track_id: TrackId::new("new"),
                    kind: TrackType::Video,
                },
                Request::Move {
                    segment_id: SegmentId::new("b-roll"),
                    track_id: TrackId::new("new"),
                    start: Micros(3_000_000),
                },
            ]
        );
    }
}
