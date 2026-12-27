//! Sync video and audio: which of the picked clips are lined up by their
//! sound, and the requests that move them once the sound has been matched.
//!
//! One picture clip stays where it is. Every other picked clip moves so its
//! sound falls on the same sound in that clip, or its timecode on the same
//! timecode. Finding where that is, is `cutlass_speech::line_up`; a screen
//! hands the shifts it found to [`sync_requests`], and the clips that are
//! then in sync to [`mute_camera_requests`] when the camera's own sound is
//! not wanted beside the recorder's.

use cutlass_model::{
    Draft, LinkageSettings, MaterialRef, Micros, Segment, SegmentId, Track, TrackId, TrackType,
};
use cutlass_session::{Request, Session, TrimEdge};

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
            Self::TooFew => {
                "pick a video clip and the sound that goes with it, at normal speed and played forwards"
            },
            Self::NoPicture => "one of the clips must be a video for the others to follow",
        })
    }
}

impl std::error::Error for SyncMiss {}

impl SyncPlan {
    /// Whether a separate sound recording is among the clips, so the videos'
    /// own sound can be muted for it.
    #[must_use]
    pub fn has_recorder(&self, draft: &Draft) -> bool {
        let mut clips = self.others.clone();
        clips.push(self.reference.clone());
        has_recorder(draft, &clips)
    }
}

/// The clips of `ids` on the timeline that are on a row of kind `kind`.
fn on_rows<'a>(
    draft: &'a Draft,
    ids: &'a [SegmentId],
    kind: TrackType,
) -> impl Iterator<Item = &'a Segment> {
    draft
        .tracks
        .iter()
        .filter(move |track| track.kind == kind)
        .flat_map(|track| &track.segments)
        .filter(|segment| ids.contains(&segment.id))
}

/// Whether `sound` is the own sound of the video clip `camera`, extracted to
/// a clip of its own: linked to it, or playing the same moments of its file
/// at the same time.
fn is_sound_of(draft: &Draft, sound: &Segment, camera: &Segment) -> bool {
    let Some(MaterialRef::Audio(audio)) = draft.materials.get(sound.material_id.as_str()) else {
        return false;
    };
    if audio.kind != "video_original_sound"
        || !draft
            .materials
            .same_video(audio.video_id.as_str(), camera.material_id.as_str())
    {
        return false;
    }
    let ahead = |clip: &Segment| {
        let source = clip.source_range.as_ref().map_or(0, |range| range.start.0);
        clip.target.start.0.saturating_sub(source)
    };
    let together = sound.target.start.0 < camera.target.end().0
        && camera.target.start.0 < sound.target.end().0;
    (together && ahead(sound) == ahead(camera))
        || crate::multicam::links(draft)
            .any(|pair| pair.owner == camera.id && pair.dependent == sound.id)
}

/// Whether a sound clip among `clips` is a recording of its own, and not the
/// extracted sound of one of the videos among them.
#[must_use]
pub fn has_recorder(draft: &Draft, clips: &[SegmentId]) -> bool {
    on_rows(draft, clips, TrackType::Audio).any(|sound| {
        !on_rows(draft, clips, TrackType::Video).any(|camera| is_sound_of(draft, sound, camera))
    })
}

/// The clips that play the own sound of the videos among `clips`: each
/// video, or the clips its sound was extracted to, whether or not those are
/// among `clips` too.
#[must_use]
pub fn camera_sounds<'a>(draft: &'a Draft, clips: &'a [SegmentId]) -> Vec<&'a Segment> {
    let cameras: Vec<&Segment> = on_rows(draft, clips, TrackType::Video).collect();
    let silent = |camera: &Segment| {
        matches!(
            draft.materials.get(camera.material_id.as_str()),
            Some(MaterialRef::Video(video)) if video.has_sound_separated
        )
    };
    let sounds = draft
        .tracks
        .iter()
        .filter(|track| track.kind == TrackType::Audio)
        .flat_map(|track| &track.segments)
        .filter(|sound| {
            cameras
                .iter()
                .any(|camera| is_sound_of(draft, sound, camera))
        });
    cameras
        .iter()
        .copied()
        .filter(|camera| !silent(camera))
        .chain(sounds)
        .collect()
}

/// The requests that mute the own sound of the videos among `synced`, the
/// clips that play in sync, so only the recorder is heard: see
/// [`camera_sounds`]. None when no recorder is among them: muting would
/// leave them silent.
#[must_use]
pub fn mute_camera_requests(draft: &Draft, synced: &[SegmentId]) -> Vec<Request> {
    if !has_recorder(draft, synced) {
        return Vec::new();
    }
    camera_sounds(draft, synced)
        .into_iter()
        .filter(|segment| segment.volume != 0.0 || crate::isolate::keys_volume(segment))
        .flat_map(crate::isolate::silence_requests)
        .collect()
}

/// A clip whose sound can be matched: a movie or a sound file, playing
/// forwards at its own speed. A clip slowed, sped up or reversed plays its
/// sound at another pace, and its shift would not be one number.
fn matchable(draft: &Draft, track: &Track, segment: &Segment) -> bool {
    let media = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => !video.path.is_empty() && !video.is_model(),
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
    /// The clips that move. A camera's own extracted sound, which goes where
    /// the camera does, is in none of these lists.
    pub moved: Vec<SegmentId>,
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

/// The clip `id` and its track.
fn clip_of<'a>(draft: &'a Draft, id: &SegmentId) -> Option<(&'a Track, &'a Segment)> {
    draft
        .tracks
        .iter()
        .flat_map(|track| track.segments.iter().map(move |segment| (track, segment)))
        .find(|(_, segment)| segment.id == *id)
}

/// The requests planned so far, with the draft as they leave it. What an
/// edit moves besides its own clip, a packed row closing up or linked clips
/// following along, is read from there and not worked out a second time.
struct Planned {
    session: Session,
    requests: Vec<Request>,
}

impl Planned {
    fn draft(&self) -> &Draft {
        self.session.draft()
    }

    fn add(&mut self, requests: Vec<Request>) {
        if requests.is_empty() {
            return;
        }
        // Refused here, they are refused with the reason once they are sent.
        let _ = self.session.apply(self.session.revision(), &requests);
        self.requests.extend(requests);
    }

    /// Make `edit` to clip `id` with the clips of `picked` that are linked to
    /// it left where they are, as each of those is placed for itself. `edit`
    /// gives the id the clip goes by after it.
    fn alone(
        &mut self,
        id: &SegmentId,
        picked: &[SegmentId],
        edit: impl FnOnce(&mut Self) -> SegmentId,
    ) -> SegmentId {
        let apart: Vec<SegmentId> = crate::multicam::links(self.draft())
            .filter(|pair| pair.owner == *id && picked.contains(&pair.dependent))
            .map(|pair| pair.dependent.clone())
            .collect();
        self.add(
            apart
                .iter()
                .map(|dependent| Request::Unlink {
                    segment_id: dependent.clone(),
                })
                .collect(),
        );
        let plays = edit(self);
        self.add(
            apart
                .into_iter()
                .map(|dependent| Request::Link {
                    owner: plays.clone(),
                    dependent,
                })
                .collect(),
        );
        plays
    }

    /// Whether clip `id` is on the timeline and does not start at `start`.
    fn is_off(&self, id: &SegmentId, start: i64) -> bool {
        clip_of(self.draft(), id).is_some_and(|(_, segment)| segment.target.start.0 != start)
    }

    /// Put clip `id` at `start`, on its lane when that is free there and
    /// does not pack, else on a new one named by `fresh`.
    fn put(&mut self, id: &SegmentId, start: i64, fresh: &mut impl FnMut() -> TrackId) {
        let Some((track, segment)) = clip_of(self.draft(), id) else {
            return;
        };
        if segment.target.start.0 == start {
            return;
        }
        let end = start.saturating_add(segment.target.duration.0);
        let packed = track.is_main() && self.draft().config.maintrack_adsorb;
        let clear = track.segments.iter().all(|other| {
            other.id == *id || end <= other.target.start.0 || other.target.end().0 <= start
        });
        let mut requests = Vec::new();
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
        requests.push(Request::Move {
            segment_id: id.clone(),
            track_id,
            start: Micros(start),
        });
        self.add(requests);
    }
}

/// The camera whose own sound the clip `id` is, extracted and still played
/// in step with it, when `picked` has both.
fn camera_of<'a>(
    draft: &'a Draft,
    id: &SegmentId,
    picked: impl Fn(&SegmentId) -> bool,
) -> Option<&'a SegmentId> {
    crate::multicam::links(draft)
        .find(|pair| {
            pair.dependent == *id && picked(&pair.owner) && crate::multicam::takes_back(draft, pair)
        })
        .map(|pair| &pair.owner)
}

/// The requests that line clips up to `reference`, as one undo step.
///
/// `shifts` gives, for each clip, how long after the reference's start its
/// own start belongs, in microseconds; negative is before. A clip stays on
/// its lane when the lane is free there. Otherwise, and for a clip on the
/// main track while the magnet would take it back, a lane of its kind
/// opens for it, named by `fresh`. `reference` never moves, so a recorder
/// that was started before it can belong before the timeline's start: the
/// part there is trimmed off, and the rest plays from the start. A clip
/// others are linked to is cut there instead, and what is left of it has an
/// id of its own, so a request that names it goes before these. A camera's
/// own extracted sound goes where the camera does, whatever its shift says.
/// `linkage` is how the session that takes the requests follows its links.
pub fn sync_requests(
    draft: &Draft,
    linkage: LinkageSettings,
    reference: &SegmentId,
    shifts: &[(SegmentId, i64)],
    mut fresh: impl FnMut() -> TrackId,
) -> SyncMoves {
    let mut moves = SyncMoves::default();
    let Some((_, anchor)) = clip_of(draft, reference) else {
        moves.left = shifts.iter().map(|(id, _)| id.clone()).collect();
        return moves;
    };
    let mut session = Session::open(draft.clone());
    session.set_linkage(linkage);
    let mut planned = Planned {
        session,
        requests: Vec::new(),
    };
    let picked: Vec<SegmentId> = shifts.iter().map(|(id, _)| id.clone()).collect();
    let shift_of = |id: &SegmentId| {
        if id == reference {
            return Some(0);
        }
        let mut all = shifts.iter();
        all.find(|(other, _)| other == id).map(|(_, shift)| *shift)
    };
    // Each clip by its id and the one it goes by after its own edit, and
    // where it goes.
    let mut wanted: Vec<(&SegmentId, SegmentId, i64)> = Vec::new();
    for (id, shift) in shifts {
        let camera = camera_of(draft, id, |other| shift_of(other).is_some());
        let shift = camera.and_then(shift_of).unwrap_or(*shift);
        let start = anchor.target.start.0.saturating_add(shift);
        let placed = clip_of(planned.draft(), id).map(|(_, segment)| segment.target.clone());
        let Some(target) = placed.filter(|target| start.saturating_add(target.duration.0) > 0)
        else {
            if camera.is_none() {
                moves.left.push(id.clone());
            }
            continue;
        };
        if start == target.start.0 {
            wanted.push((id, id.clone(), start));
            continue;
        }
        let plays = planned.alone(id, &picked, |planned| {
            let mut plays = id.clone();
            if start < 0 {
                let early = start.saturating_neg();
                let time = Micros(target.start.0.saturating_add(early));
                if owns_links(planned.draft(), id) {
                    // A trimmed start pushes linked clips along with it. A cut
                    // leaves each with the piece it plays under, and the first
                    // piece goes with what was only under that.
                    plays = unused_id(planned.draft(), id);
                    planned.add(vec![
                        Request::Split {
                            segment_id: id.clone(),
                            at: time,
                            right_id: plays.clone(),
                        },
                        Request::Remove {
                            segment_id: id.clone(),
                        },
                    ]);
                } else {
                    planned.add(vec![Request::Trim {
                        segment_id: id.clone(),
                        edge: TrimEdge::Start,
                        time,
                    }]);
                }
            }
            planned.put(&plays, start.max(0), &mut fresh);
            plays
        });
        if start < 0 && camera.is_none() {
            moves.trimmed.push((id.clone(), start.saturating_neg()));
        }
        wanted.push((id, plays, start.max(0)));
    }
    // One in its place already goes out of it when a clip before it leaves a
    // packed row, or one it is linked to moves.
    for (_, plays, start) in &wanted {
        if planned.is_off(plays, *start) {
            planned.alone(plays, &picked, |planned| {
                planned.put(plays, *start, &mut fresh);
                plays.clone()
            });
        }
    }
    moves.moved = wanted
        .iter()
        .filter(|(id, plays, _)| {
            camera_of(draft, id, |other| shift_of(other).is_some()).is_none()
                && planned.requests.iter().any(
                    |request| matches!(request, Request::Move { segment_id, .. } if segment_id == plays),
                )
        })
        .map(|(id, _, _)| (*id).clone())
        .collect();
    moves.requests = planned.requests;
    moves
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
            ..
        } = sync_requests(
            &draft,
            LinkageSettings::default(),
            &reference,
            &shifts,
            &mut fresh,
        );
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
            LinkageSettings::default(),
            &reference,
            &[(SegmentId::new("take"), -2_000_000)],
            &mut fresh,
        );
        assert_eq!(moves, SyncMoves::default());
        let SyncMoves { requests, left, .. } = sync_requests(
            &draft,
            LinkageSettings::default(),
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
            let moves = sync_requests(
                &draft,
                LinkageSettings::default(),
                &SegmentId::new("video"),
                &shifts,
                || TrackId::new("new"),
            );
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
            LinkageSettings::default(),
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
            LinkageSettings::default(),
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

    /// The main row packed with camera "a" and those of `more`, each with how
    /// many seconds it runs, one after the other.
    fn packed(more: &[(&str, i64)]) -> Draft {
        let mut draft = Draft::empty("D");
        assert!(draft.config.maintrack_adsorb, "the magnet is on");
        let mut at = 0;
        for (id, seconds) in [("a", 20)].iter().chain(more) {
            draft.materials.videos.push(MaterialVideo {
                id: MaterialId::new(format!("m-{id}")),
                kind: "video".to_owned(),
                path: format!("/m/{id}.mov"),
                duration: Micros(60_000_000),
                has_audio: true,
                ..MaterialVideo::default()
            });
            let length = seconds * 1_000_000;
            let mut clip = Segment::new(*id, format!("m-{id}"), TimeRange::new(at, length));
            clip.source_range = Some(TimeRange::new(0, length));
            draft.tracks[0].segments.push(clip);
            at += length;
        }
        draft
    }

    /// `draft` with the clips lined up to `reference`, as one undo step.
    fn lined_up(draft: &Draft, reference: &str, shifts: &[(&str, i64)]) -> (SyncMoves, Draft) {
        let shifts: Vec<_> = shifts
            .iter()
            .map(|(id, shift)| (SegmentId::new(*id), *shift))
            .collect();
        let mut made = 0;
        let moves = sync_requests(
            draft,
            LinkageSettings::default(),
            &SegmentId::new(reference),
            &shifts,
            || {
                made += 1;
                TrackId::new(format!("new-{made}"))
            },
        );
        let mut session = Session::open(draft.clone());
        session.apply(0, &moves.requests).unwrap();
        let after = session.draft().clone();
        session.undo().unwrap();
        assert_eq!(session.draft(), draft);
        (moves, after)
    }

    /// Where the clip `id` plays, and where in its file it begins.
    fn plays(draft: &Draft, id: &str) -> (TimeRange, i64) {
        let clip = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| segment.id.as_str() == id);
        let clip = clip.unwrap_or_else(|| panic!("no clip {id}"));
        let source = clip.source_range.as_ref().unwrap();
        assert_eq!(source.duration, clip.target.duration, "{id}");
        (clip.target.clone(), source.start.0)
    }

    #[test]
    fn a_camera_leaving_the_packed_row_does_not_put_the_next_ones_trim_off() {
        const S: i64 = 1_000_000;
        for b_length in [20, 5] {
            for b in [2 * S, -2 * S] {
                let draft = packed(&[("b", b_length), ("c", 20)]);
                let (moves, after) = lined_up(&draft, "a", &[("b", b), ("c", -3 * S)]);
                let why = format!("b runs {b_length} s and moves {b}");
                assert_eq!(plays(&after, "a"), (TimeRange::new(0, 20 * S), 0), "{why}");
                let cut = (-b).max(0);
                let left = TimeRange::new(b.max(0), b_length * S - cut);
                assert_eq!(plays(&after, "b"), (left, cut), "{why}");
                let left = TimeRange::new(0, 17 * S);
                assert_eq!(plays(&after, "c"), (left, 3 * S), "{why}");
                assert!(moves.trimmed.contains(&(SegmentId::new("c"), 3 * S)));
            }
        }
    }

    #[test]
    fn a_camera_in_place_already_stays_there_when_the_row_closes_up() {
        const S: i64 = 1_000_000;
        let draft = packed(&[("b", 5), ("c", 20)]);
        // "c" is where it belongs until "b" leaves the row before it.
        for shifts in [[("b", S), ("c", 25 * S)], [("c", 25 * S), ("b", S)]] {
            let (_, after) = lined_up(&draft, "a", &shifts);
            assert_eq!(plays(&after, "b").0, TimeRange::new(S, 5 * S));
            assert_eq!(plays(&after, "c").0, TimeRange::new(25 * S, 20 * S));
        }
    }

    #[test]
    fn a_camera_and_its_own_extracted_sound_picked_together_stay_in_step() {
        const S: i64 = 1_000_000;
        for magnet in [true, false] {
            for shift in [-3 * S, 2 * S] {
                let mut draft = packed(&[("b", 20)]);
                draft.config.maintrack_adsorb = magnet;
                let mut above = Track::main("above");
                above.flag = cutlass_model::TrackFlag::SubVideo;
                above.segments = draft.tracks[0].segments.split_off(1);
                above.segments[0].target.start = Micros(0);
                draft.tracks.insert(0, above);
                let mut session = Session::open(draft);
                let extract = Request::ExtractAudio {
                    source_id: "b".into(),
                    track_id: "own".into(),
                    segment_id: "b-sound".into(),
                    material_id: "m-b-sound".into(),
                };
                session.apply(0, &[extract]).unwrap();
                let draft = session.draft().clone();
                let plan = sync_plan(&draft, &ids(&["a", "b", "b-sound"])).unwrap();
                assert_eq!(plan.others, ids(&["b", "b-sound"]));
                // Heard twice, the same sound is placed a little apart.
                let shifts = [("b", shift), ("b-sound", shift - 1_500)];
                let (moves, after) = lined_up(&draft, "a", &shifts);
                assert!(moves.left.is_empty());
                let cut = (-shift).max(0);
                let wanted = (TimeRange::new(shift.max(0), 20 * S - cut), cut);
                assert_eq!(plays(&after, "b"), wanted, "{magnet} {shift}");
                assert_eq!(plays(&after, "b-sound"), wanted, "{magnet} {shift}");
                // The sound can still go back into its camera.
                let recover = Request::RecoverAudio {
                    segment_id: "b".into(),
                };
                let mut session = Session::open(after);
                session.apply(0, &[recover]).unwrap();
                let mut left = session.draft().tracks.iter().flat_map(|t| &t.segments);
                assert!(left.all(|clip| clip.id.as_str() != "b-sound"));
            }
        }
    }

    #[test]
    fn a_cameras_extracted_sound_is_muted_with_it_and_is_no_recorder() {
        let extracted = |source: &str| Request::ExtractAudio {
            source_id: source.into(),
            track_id: "own".into(),
            segment_id: format!("{source}-sound").as_str().into(),
            material_id: format!("m-{source}-sound").as_str().into(),
        };
        let mut session = Session::open(draft());
        session.apply(0, &[extracted("video")]).unwrap();
        let sound_of = |draft: &Draft, id: &str| {
            let mut clips = draft.tracks.iter().flat_map(|track| &track.segments);
            clips.find(|clip| clip.id.as_str() == id).unwrap().volume
        };
        // Alone with its camera it is not a recording to mute it for.
        let own = ids(&["video", "video-sound"]);
        assert!(!has_recorder(session.draft(), &own));
        assert!(mute_camera_requests(session.draft(), &own).is_empty());
        // Another camera's sound is.
        assert!(has_recorder(
            session.draft(),
            &ids(&["second", "video-sound"])
        ));

        // Whether it was picked or not, and with its link taken off too.
        for picked in [&["video", "take"][..], &["video", "video-sound", "take"]] {
            for linked in [true, false] {
                let mut session = Session::open(session.draft().clone());
                if !linked {
                    let unlink = Request::Unlink {
                        segment_id: "video-sound".into(),
                    };
                    session.apply(0, &[unlink]).unwrap();
                }
                let requests = mute_camera_requests(session.draft(), &ids(picked));
                let revision = session.revision();
                session.apply(revision, &requests).unwrap();
                let after = session.draft();
                assert_eq!(sound_of(after, "video-sound"), 0.0, "{picked:?} {linked}");
                assert_eq!(sound_of(after, "take"), 1.0);
                assert_eq!(sound_of(after, "second"), 1.0);
                assert!(mute_camera_requests(after, &ids(picked)).is_empty());
            }
        }
    }
}
