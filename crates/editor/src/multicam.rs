//! Multi-camera clips: which of the picked clips can become angles, and
//! which angle each belongs to once they are on one clock.
//!
//! Finding the clock is `cutlass_speech::line_up`. A screen hands what it
//! found of each clip to [`multicam_angles`], and what comes back goes into
//! one `create_multicam` request.

use std::collections::HashSet;

use cutlass_model::{
    Draft, LinkPair, MaterialRef, Micros, Segment, SegmentId, TimeRange, Track, TrackType,
};
use cutlass_session::{AngleClip, NewAngle};

use crate::gesture::constant_speed;

/// Two parts of one camera's take that overlap by no more than this still
/// follow one another: a camera splits a long take into files with nothing
/// between them, and the sound places each a little off.
const SPLIT_SLACK: i64 = 40_000;

/// A picked clip that can be an angle, or a part of one.
#[derive(Clone, Debug, PartialEq)]
pub struct AngleTake {
    pub id: SegmentId,
    /// It shows something. A sound recorder's clip does not.
    pub picture: bool,
    /// The row it is on, as its place in the track list.
    pub row: usize,
    /// The file it plays as the draft names it. Empty for a compound clip.
    pub path: String,
    /// The part of its media it plays.
    pub range: TimeRange,
    /// Its sound is turned all the way down or muted on the timeline, or was
    /// taken off, so it is not the one to hear.
    pub silent: bool,
}

/// The clips a new multi-camera clip is made of.
#[derive(Clone, Debug, PartialEq)]
pub struct MulticamPlan {
    /// Pictures first, from the main row up, then sounds; in time order on
    /// each row.
    pub takes: Vec<AngleTake>,
    /// The picked clips that cannot be angles, and stay where they are. A
    /// camera's own extracted sound is not one: it goes in with the camera.
    pub left_out: Vec<SegmentId>,
}

/// Why the picked clips cannot become a multi-camera clip.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MulticamMiss {
    /// Fewer than two of them can be angles.
    TooFew,
    /// None of those has a picture.
    NoPicture,
    /// One of the picked clips is a multi-camera clip already, whose angles
    /// were chosen when it was made.
    HasAngles,
}

impl std::fmt::Display for MulticamMiss {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::TooFew => {
                "pick two or more clips of the same moment, at normal speed and played forwards"
            }
            Self::NoPicture => "one of the clips must be a video",
            Self::HasAngles => {
                "a multi-camera clip takes no more cameras; pick all the recordings themselves and make another"
            }
        })
    }
}

impl std::error::Error for MulticamMiss {}

/// What was found of one clip: where it goes, and how good its sound is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlacedTake {
    /// When it starts on the clock all the clips share, in microseconds.
    pub start: i64,
    /// What placed it: one of the words of [`cutlass_model::Angle`].
    pub sync: &'static str,
    /// From 0 to 1. `None` for the clip the others were matched to.
    pub confidence: Option<f64>,
    pub drift_ppm: Option<f64>,
    /// Sound or timecode ties it to the clip the others were matched to.
    /// Otherwise its place is a guess.
    pub sure: bool,
    /// How loud it is, in decibels under full scale. `None` for silence.
    pub loudness: Option<f32>,
    /// It was recorded too loud.
    pub clips: bool,
}

/// The angles of a new multi-camera clip.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedAngles {
    pub angles: Vec<NewAngle>,
    /// The takes in each angle, as places in [`MulticamPlan::takes`].
    pub members: Vec<Vec<usize>>,
    /// The angle to hear all through. `None` when no sound was found.
    pub sound: Option<String>,
}

fn picture_row(track: &Track) -> bool {
    matches!(track.kind, TrackType::Video | TrackType::Mixed)
}

/// `segment` as a take, when a multi-camera clip can hold it: footage, a
/// sound or a compound clip, played forwards at normal speed. A photo has
/// no moment it was shot over, and a template is one closed clip.
fn take_of(draft: &Draft, row: usize, track: &Track, segment: &Segment) -> Option<AngleTake> {
    let (picture, path) = match draft.materials.get(segment.material_id.as_str())? {
        MaterialRef::Video(video) if picture_row(track) && !video.is_still() => {
            if video.path.is_empty() {
                return None;
            }
            (true, video.path.clone())
        }
        MaterialRef::Draft(compound) if picture_row(track) => {
            if compound.template || compound.multicam.is_some() || compound.draft.is_none() {
                return None;
            }
            (true, String::new())
        }
        MaterialRef::Audio(audio) if track.kind == TrackType::Audio && !audio.path.is_empty() => {
            (false, audio.path.clone())
        }
        _ => return None,
    };
    let normal = constant_speed(draft, segment).is_some_and(|speed| (speed - 1.0).abs() <= 1.0e-9);
    if segment.reverse || !normal || segment.target.duration.0 <= 0 {
        return None;
    }
    let range = segment
        .source_range
        .clone()
        .filter(|range| range.duration.0 > 0 && range.start.0 >= 0)
        .unwrap_or_else(|| TimeRange::new(0, segment.target.duration.0));
    Some(AngleTake {
        id: segment.id.clone(),
        picture,
        row,
        path,
        range,
        silent: is_silent(draft, track, segment),
    })
}

/// Whether nothing is heard of `segment` where it is: itself, or the clip
/// its sound was extracted to when that goes back into it.
fn is_silent(draft: &Draft, track: &Track, segment: &Segment) -> bool {
    let down = |track: &Track, segment: &Segment| {
        track.attribute.is_muted()
            || !segment.visible
            || (segment.volume <= 0.0 && !crate::isolate::keys_volume(segment))
    };
    let taken_off = matches!(
        draft.materials.get(segment.material_id.as_str()),
        Some(MaterialRef::Video(video)) if video.has_sound_separated
    );
    if !taken_off {
        return down(track, segment);
    }
    let own: HashSet<&SegmentId> = links(draft)
        .filter(|pair| pair.owner == segment.id && takes_back(draft, pair))
        .map(|pair| &pair.dependent)
        .collect();
    !draft.tracks.iter().any(|track| {
        let mut sounds = track
            .segments
            .iter()
            .filter(|other| own.contains(&other.id));
        sounds.any(|sound| !down(track, sound))
    })
}

pub(crate) fn links(draft: &Draft) -> impl Iterator<Item = &LinkPair> {
    draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
}

/// Whether `pair` is a picture and the sound extracted from it, which still
/// plays the same part of it the same way, so it can go back in.
pub(crate) fn takes_back(draft: &Draft, pair: &LinkPair) -> bool {
    let find = |id: &SegmentId| {
        draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .find(|segment| &segment.id == id)
    };
    let (Some(picture), Some(sound)) = (find(&pair.owner), find(&pair.dependent)) else {
        return false;
    };
    let Some(MaterialRef::Audio(audio)) = draft.materials.get(sound.material_id.as_str()) else {
        return false;
    };
    audio.kind == "video_original_sound"
        && draft
            .materials
            .same_video(audio.video_id.as_str(), picture.material_id.as_str())
        && picture.target == sound.target
        && picture.source_range == sound.source_range
        && picture.reverse == sound.reverse
}

/// The picked sounds that were extracted from a picked picture and still
/// play the same part of it: they go back into it.
fn own_sounds(draft: &Draft, selection: &[SegmentId]) -> HashSet<SegmentId> {
    links(draft)
        .filter(|pair| selection.contains(&pair.owner) && selection.contains(&pair.dependent))
        .filter(|pair| takes_back(draft, pair))
        .map(|pair| pair.dependent.clone())
        .collect()
}

/// The clips of `selection` a multi-camera clip can be made of.
pub fn multicam_plan(draft: &Draft, selection: &[SegmentId]) -> Result<MulticamPlan, MulticamMiss> {
    let plan = line_up_plan(draft, selection)?;
    if !plan.has_picture() {
        return Err(MulticamMiss::NoPicture);
    }
    Ok(plan)
}

impl MulticamPlan {
    /// Whether one of the clips has a picture, as a multi-camera clip
    /// needs. Sound recorders alone can still be lined up.
    #[must_use]
    pub fn has_picture(&self) -> bool {
        self.takes.iter().any(|take| take.picture)
    }
}

/// The clips of `selection` that can be put on one clock, whether or not
/// any has a picture.
pub fn line_up_plan(draft: &Draft, selection: &[SegmentId]) -> Result<MulticamPlan, MulticamMiss> {
    // Most selections are one clip, and a menu asks on every frame.
    if selection.len() < 2 {
        return Err(MulticamMiss::TooFew);
    }
    let own = own_sounds(draft, selection);
    let mut takes = Vec::new();
    let mut left_out = Vec::new();
    for (row, track) in draft.tracks.iter().enumerate() {
        for segment in &track.segments {
            if !selection.contains(&segment.id) || own.contains(&segment.id) {
                continue;
            }
            match take_of(draft, row, track, segment) {
                Some(take) => takes.push((segment.target.start.0, take)),
                None => left_out.push(segment.id.clone()),
            }
        }
    }
    if takes.len() < 2 {
        let has_angles = |id: &SegmentId| {
            let mut clips = draft.tracks.iter().flat_map(|track| &track.segments);
            clips.any(|clip| {
                clip.id == *id
                    && matches!(
                        draft.materials.get(clip.material_id.as_str()),
                        Some(MaterialRef::Draft(material)) if material.multicam.is_some()
                    )
            })
        };
        return Err(if left_out.iter().any(has_angles) {
            MulticamMiss::HasAngles
        } else {
            MulticamMiss::TooFew
        });
    }
    let main = draft.tracks.iter().position(Track::is_main).unwrap_or(0);
    takes.sort_by_key(|(start, take)| (!take.picture, take.row.abs_diff(main), take.row, *start));
    Ok(MulticamPlan {
        takes: takes.into_iter().map(|(_, take)| take).collect(),
        left_out,
    })
}

/// Whether the clips on one row are one camera, or one recorder, that was
/// stopped and started: other picked clips are on other rows, these are
/// surely placed, and on the shared clock they follow one another as they
/// do on the row. Clips of several cameras put one after the other on a
/// row overlap there.
fn one_camera(group: &[usize], takes: &[AngleTake], placed: &[PlacedTake]) -> bool {
    if group.len() < 2 || group.len() == takes.len() {
        return false;
    }
    group.iter().all(|&at| placed[at].sure)
        && group.windows(2).all(|pair| {
            let end = placed[pair[0]]
                .start
                .saturating_add(takes[pair[0]].range.duration.0);
            placed[pair[0]].start < placed[pair[1]].start
                && end.saturating_sub(placed[pair[1]].start) <= SPLIT_SLACK
        })
}

/// How well a word for a place can be trusted, the least first.
fn trust(sync: &str) -> u8 {
    match sync {
        cutlass_model::Angle::BY_SOUND => 3,
        cutlass_model::Angle::BY_TIMECODE => 2,
        cutlass_model::Angle::BY_CREATED => 1,
        _ => 0,
    }
}

/// The angles of `plan` with each clip where `placed` says, and which one
/// to hear. `None` when `placed` is not one place for each take.
///
/// Each clip is an angle of its own, but for a camera that was stopped and
/// started: clips on one row that follow one another.
///
/// The sound is a recorder's when there is one, else a camera's, of those
/// that are heard on the timeline: one that plays through at least half of
/// what the longest does, surely placed, not recorded too loud, and the
/// loudest of those.
#[must_use]
pub fn multicam_angles(plan: &MulticamPlan, placed: &[PlacedTake]) -> Option<PlannedAngles> {
    let takes = &plan.takes;
    if placed.len() != takes.len() {
        return None;
    }
    let mut members: Vec<Vec<usize>> = Vec::new();
    let mut at = 0;
    while at < takes.len() {
        let row = takes[at].row;
        let next = takes[at..]
            .iter()
            .position(|take| take.row != row)
            .map_or(takes.len(), |after| at + after);
        let group: Vec<usize> = (at..next).collect();
        if one_camera(&group, takes, placed) {
            members.push(group);
        } else {
            members.extend(group.into_iter().map(|one| vec![one]));
        }
        at = next;
    }
    let angles: Vec<NewAngle> = members
        .iter()
        .enumerate()
        .map(|(place, group)| {
            let mut from = i64::MIN;
            let clips = group
                .iter()
                .map(|&one| {
                    // Parts of a split take are put end to end.
                    let start = placed[one].start.max(from);
                    from = start.saturating_add(takes[one].range.duration.0);
                    AngleClip {
                        segment_id: takes[one].id.clone(),
                        start: Micros(start),
                    }
                })
                .collect();
            // What is said of the angle is said of its least sure part.
            let least = group.iter().map(|&one| &placed[one]).min_by(|a, b| {
                (trust(a.sync), a.confidence.unwrap_or(1.0))
                    .partial_cmp(&(trust(b.sync), b.confidence.unwrap_or(1.0)))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let drift = group
                .iter()
                .filter_map(|&one| placed[one].drift_ppm)
                .max_by(|a, b| a.abs().total_cmp(&b.abs()));
            NewAngle {
                id: format!("angle-{}", place + 1),
                name: String::new(),
                clips,
                sync: least.map(|one| one.sync.to_owned()).unwrap_or_default(),
                confidence: least.and_then(|one| one.confidence),
                drift_ppm: drift,
            }
        })
        .collect();
    // One that is silent on the timeline is not chosen for its file's sound.
    let loudness = |one: usize| placed[one].loudness.filter(|_| !takes[one].silent);
    let sounding: Vec<i64> = members
        .iter()
        .map(|group| {
            group
                .iter()
                .filter(|&&one| loudness(one).is_some())
                .map(|&one| takes[one].range.duration.0)
                .sum()
        })
        .collect();
    let longest = sounding.iter().copied().max().unwrap_or_default();
    let mut best = None;
    for (index, group) in members.iter().enumerate() {
        let Some(loud) = group
            .iter()
            .filter_map(|&one| loudness(one))
            .max_by(f32::total_cmp)
        else {
            continue;
        };
        let rank = (
            sounding[index] >= longest / 4 * 3,
            !takes[group[0]].picture,
            group.iter().all(|&one| placed[one].sure),
            !group.iter().any(|&one| placed[one].clips),
            loud,
        );
        if best.as_ref().is_none_or(|(_, than)| rank > *than) {
            best = Some((index, rank));
        }
    }
    Some(PlannedAngles {
        sound: best.map(|(index, _)| angles[index].id.clone()),
        angles,
        members,
    })
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Angle, MaterialAudio, MaterialDraft, MaterialVideo, Multicam};

    use super::*;

    const SECOND: i64 = 1_000_000;

    fn video(id: &str) -> MaterialVideo {
        MaterialVideo {
            id: id.into(),
            kind: "video".to_owned(),
            path: format!("{id}.mp4"),
            duration: Micros(60 * SECOND),
            ..MaterialVideo::default()
        }
    }

    fn clip(id: &str, material: &str, start: i64, length: i64) -> Segment {
        let mut segment = Segment::new(
            id,
            material,
            TimeRange::new(start * SECOND, length * SECOND),
        );
        segment.source_range = Some(TimeRange::new(0, length * SECOND));
        segment
    }

    fn sounds(id: &str) -> Track {
        let mut track = Track::main(id);
        track.kind = TrackType::Audio;
        track
    }

    /// Two cameras on the main row, one over it, and a recorder.
    fn draft() -> Draft {
        let mut draft = Draft::empty("draft");
        for id in ["a", "b", "c"] {
            draft.materials.videos.push(video(id));
        }
        draft.materials.audios.push(MaterialAudio {
            id: "r".into(),
            path: "r.wav".to_owned(),
            duration: Micros(60 * SECOND),
            ..MaterialAudio::default()
        });
        draft.tracks[0].segments = vec![clip("a1", "a", 0, 10), clip("b1", "b", 10, 8)];
        let mut over = Track::main("over");
        over.flag = cutlass_model::TrackFlag::SubVideo;
        over.segments = vec![clip("c1", "c", 0, 9)];
        // The top row is the first.
        draft.tracks.insert(0, over);
        let mut sound = sounds("sound");
        sound.segments = vec![clip("r1", "r", 0, 20)];
        draft.tracks.push(sound);
        draft
    }

    fn ids(names: &[&str]) -> Vec<SegmentId> {
        names.iter().map(|name| SegmentId::new(*name)).collect()
    }

    fn named(takes: &[AngleTake]) -> Vec<&str> {
        takes.iter().map(|take| take.id.as_str()).collect()
    }

    fn at(start: i64) -> PlacedTake {
        PlacedTake {
            start,
            sync: Angle::BY_SOUND,
            confidence: Some(0.9),
            drift_ppm: None,
            sure: true,
            loudness: Some(-20.0),
            clips: false,
        }
    }

    #[test]
    fn cameras_come_before_recorders_whatever_order_they_were_picked_in() {
        let plan = multicam_plan(&draft(), &ids(&["r1", "c1", "b1", "a1"])).unwrap();
        assert_eq!(named(&plan.takes), ["a1", "b1", "c1", "r1"]);
        assert!(plan.left_out.is_empty());
        assert_eq!(plan.takes[3].path, "r.wav");
        assert!(!plan.takes[3].picture);
    }

    #[test]
    fn it_takes_two_clips_and_a_picture() {
        let mut draft = draft();
        draft.tracks[2].segments.push(clip("r2", "r", 20, 20));
        for few in [&["a1"][..], &[], &["a1", "gone"]] {
            assert_eq!(multicam_plan(&draft, &ids(few)), Err(MulticamMiss::TooFew));
        }
        assert_eq!(
            multicam_plan(&draft, &ids(&["r1", "r2"])),
            Err(MulticamMiss::NoPicture)
        );
        // Two recorders alone still go on one clock.
        let plan = line_up_plan(&draft, &ids(&["r1", "r2"])).unwrap();
        assert_eq!(plan.takes.len(), 2);
        assert!(!plan.has_picture());
        assert_eq!(
            line_up_plan(&draft, &ids(&["r1", "gone"])),
            Err(MulticamMiss::TooFew)
        );
    }

    #[test]
    fn a_camera_beside_a_multi_camera_clip_is_told_how_to_get_in() {
        let mut draft = draft();
        draft.materials.drafts.push(MaterialDraft {
            id: "cam".into(),
            draft: Some(Box::new(Draft::empty("inside"))),
            multicam: Some(Multicam::default()),
            ..MaterialDraft::default()
        });
        let made = clip("made", "cam", 100, 10);
        draft.tracks[0].segments.push(made);
        assert_eq!(
            multicam_plan(&draft, &ids(&["made", "a1"])),
            Err(MulticamMiss::HasAngles)
        );
        // With two others the clip is made of those.
        let plan = multicam_plan(&draft, &ids(&["made", "a1", "r1"])).unwrap();
        assert_eq!(plan.left_out, ids(&["made"]));
    }

    #[test]
    fn a_clip_that_cannot_keep_step_is_left_out() {
        let mut draft = draft();
        draft.materials.videos[0].kind = "photo".to_owned();
        draft.tracks[1].segments[1].speed = 2.0;
        draft.tracks[0].segments[0].reverse = true;
        let all = ids(&["a1", "b1", "c1", "r1"]);
        assert_eq!(multicam_plan(&draft, &all), Err(MulticamMiss::TooFew));
        draft.tracks[0].segments[0].reverse = false;
        let plan = multicam_plan(&draft, &all).unwrap();
        assert_eq!(named(&plan.takes), ["c1", "r1"]);
        assert_eq!(plan.left_out, ids(&["a1", "b1"]));
    }

    #[test]
    fn a_compound_clip_can_be_an_angle_but_not_a_multi_camera_clip_or_a_template() {
        let mut draft = draft();
        let mut material = MaterialDraft::compound("nest".into(), "Nest", Draft::empty("in"));
        draft.materials.drafts.push(material.clone());
        draft.tracks[1].segments[0].material_id = "nest".into();
        let picked = ids(&["a1", "c1"]);
        let plan = multicam_plan(&draft, &picked).unwrap();
        assert_eq!(plan.takes[0].path, "");
        material.multicam = Some(Multicam::default());
        draft.materials.drafts[0] = material.clone();
        assert!(multicam_plan(&draft, &picked).is_err());
        material.multicam = None;
        material.template = true;
        draft.materials.drafts[0] = material;
        assert!(multicam_plan(&draft, &picked).is_err());
    }

    #[test]
    fn a_camera_that_was_stopped_and_started_is_one_angle() {
        let mut draft = draft();
        let plan = multicam_plan(&draft, &ids(&["a1", "b1", "c1"])).unwrap();
        // The second starts 20 ms before the first ends: one split take.
        let placed = [at(0), at(10 * SECOND - 20_000), at(2 * SECOND)];
        let made = multicam_angles(&plan, &placed).unwrap();
        assert_eq!(made.members, [vec![0, 1], vec![2]]);
        assert_eq!(made.angles[0].clips[1].start, Micros(10 * SECOND));
        assert_eq!(made.angles[1].id, "angle-2");

        // Two cameras put one after the other on the row overlap in time.
        let placed = [at(0), at(SECOND), at(2 * SECOND)];
        let made = multicam_angles(&plan, &placed).unwrap();
        assert_eq!(made.angles.len(), 3);
        // A guess does not say that they follow one another.
        let guess = PlacedTake {
            sure: false,
            ..at(12 * SECOND)
        };
        let made = multicam_angles(&plan, &[at(0), guess, at(0)]).unwrap();
        assert_eq!(made.angles.len(), 3);
        // Nor does a row that has every clip.
        draft.tracks[0].segments.clear();
        let plan = multicam_plan(&draft, &ids(&["a1", "b1"])).unwrap();
        let made = multicam_angles(&plan, &[at(0), at(11 * SECOND)]).unwrap();
        assert_eq!(made.angles.len(), 2);
        assert!(multicam_angles(&plan, &[at(0)]).is_none());
    }

    #[test]
    fn an_angle_of_parts_says_what_its_least_sure_part_does() {
        let plan = multicam_plan(&draft(), &ids(&["a1", "b1", "c1"])).unwrap();
        let mut placed = [at(0), at(11 * SECOND), at(0)];
        placed[0].confidence = None;
        placed[0].drift_ppm = Some(-30.0);
        placed[1].sync = Angle::BY_TIMECODE;
        placed[1].confidence = Some(0.8);
        placed[1].drift_ppm = Some(4.0);
        let made = multicam_angles(&plan, &placed).unwrap();
        assert_eq!(made.angles[0].sync, "timecode");
        assert_eq!(made.angles[0].confidence, Some(0.8));
        assert_eq!(made.angles[0].drift_ppm, Some(-30.0));
    }

    #[test]
    fn the_sound_is_a_recorders_then_the_loudest_that_is_not_cut_off() {
        let plan = multicam_plan(&draft(), &ids(&["a1", "b1", "c1", "r1"])).unwrap();
        let sound = |placed: [PlacedTake; 4]| multicam_angles(&plan, &placed).unwrap().sound;
        let loud = |loudness: f32| PlacedTake {
            loudness: Some(loudness),
            ..at(0)
        };
        let quiet = PlacedTake {
            loudness: None,
            ..at(0)
        };
        assert_eq!(
            sound([loud(-10.0), loud(-9.0), loud(-9.5), loud(-40.0)]).as_deref(),
            Some("angle-4")
        );
        assert_eq!(
            sound([loud(-20.0), loud(-12.0), loud(-16.0), quiet]).as_deref(),
            Some("angle-2")
        );
        let clipped = PlacedTake {
            clips: true,
            ..loud(-3.0)
        };
        assert_eq!(
            sound([loud(-20.0), clipped, loud(-16.0), quiet]).as_deref(),
            Some("angle-3")
        );
        assert_eq!(sound([quiet; 4]), None);
    }

    #[test]
    fn a_recorder_that_ran_for_a_moment_does_not_silence_the_rest() {
        let mut draft = draft();
        draft.tracks[2].segments[0] = clip("r1", "r", 0, 2);
        let plan = multicam_plan(&draft, &ids(&["a1", "c1", "r1"])).unwrap();
        let made = multicam_angles(&plan, &[at(0), at(0), at(0)]).unwrap();
        assert_eq!(made.sound.as_deref(), Some("angle-1"));
        // Nor does one that ran for little more than half of it.
        let longest = plan.takes.iter().map(|take| take.range.duration.0).max();
        let long = longest.unwrap() / 1_000_000;
        let heard = |seconds: i64| {
            let mut draft = draft.clone();
            draft.tracks[2].segments[0] = clip("r1", "r", 0, seconds);
            let plan = multicam_plan(&draft, &ids(&["a1", "c1", "r1"])).unwrap();
            multicam_angles(&plan, &[at(0), at(0), at(0)])
                .unwrap()
                .sound
        };
        assert_eq!(heard(long * 3 / 5).as_deref(), Some("angle-1"));
        assert_eq!(heard(long).as_deref(), Some("angle-3"));
    }

    #[test]
    fn a_camera_that_is_silent_on_the_timeline_is_not_the_one_heard() {
        let sound = |draft: &Draft| {
            let plan = multicam_plan(draft, &ids(&["a1", "c1"])).unwrap();
            let loud = |loudness| PlacedTake {
                loudness: Some(loudness),
                ..at(0)
            };
            multicam_angles(&plan, &[loud(-10.0), loud(-30.0)])
                .unwrap()
                .sound
        };
        let draft = draft();
        assert_eq!(sound(&draft).as_deref(), Some("angle-1"));
        // Turned down, on a muted row, or its sound taken off and deleted.
        let mut down = draft.clone();
        down.tracks[1].segments[0].volume = 0.0;
        assert_eq!(sound(&down).as_deref(), Some("angle-2"));
        let mut muted = draft.clone();
        muted.tracks[1].attribute = muted.tracks[1].attribute.with(1, true);
        assert_eq!(sound(&muted).as_deref(), Some("angle-2"));
        let mut gone = draft.clone();
        gone.materials.videos[0].has_sound_separated = true;
        assert_eq!(sound(&gone).as_deref(), Some("angle-2"));

        // Its sound on a clip of its own counts, unless that one is muted.
        let mut session = cutlass_session::Session::open(draft);
        let extract = cutlass_session::Request::ExtractAudio {
            source_id: "a1".into(),
            track_id: "own".into(),
            segment_id: "a1-sound".into(),
            material_id: "m-a1-sound".into(),
        };
        session.apply(0, &[extract]).unwrap();
        assert_eq!(sound(session.draft()).as_deref(), Some("angle-1"));
        let mute = cutlass_session::Request::SetTrackAttribute {
            track_id: "own".into(),
            bit: 1,
            on: true,
        };
        session.apply(1, &[mute]).unwrap();
        assert_eq!(sound(session.draft()).as_deref(), Some("angle-2"));
    }
}
