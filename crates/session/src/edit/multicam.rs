//! Multi-camera clips: clips shot at the same time become one clip with an
//! angle for each camera, and cuts of that clip say which angle shows.
//!
//! The clip is a compound clip ([`super::nest`]) whose inside has a row for
//! each angle. Its cuts are ordinary clips that share the one material, so
//! names, places and the sound choice are set once for all of them. Lining
//! the clips up is done before: a request brings each clip's start on a
//! clock the clips share.

use std::collections::{BTreeMap, HashMap, HashSet};

use cutlass_model::{
    Angle, CommonKeyframe, CommonKeyframeGroup, Draft, LinkPair, LinkageSettings,
    MaterialAudioFade, MaterialDraft, MaterialId, MaterialRef, Micros, Multicam, Segment,
    SegmentId, SpeedPoint, TimeRange, Track, TrackFlag, TrackId, TrackType, VOLUME_KEY,
};
use serde::{Deserialize, Serialize};

use super::flatten::{fade_of, is_volume, volume_keys};
use super::nest::{self, end, ensure_apart, is_picture_row, length_of};
use super::speed::{curve_points, map_timeline_to_source, timeline_speed};
use super::{EditError, MAX_TIMELINE, ensure_unlocked, locate, seconds};
use crate::request::Request;

mod put_back;

/// The most angles a multi-camera clip is made of.
pub const MAX_ANGLES: usize = 64;
/// The most cuts one request makes.
pub const MAX_ANGLE_CUTS: usize = 5000;
/// The most letters of an angle's name that are kept.
pub const MAX_ANGLE_NAME: usize = 80;
/// What a new multi-camera clip is called.
const MULTICAM_NAME: &str = "Multi-camera clip";

/// One angle of a new multi-camera clip.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct NewAngle {
    pub id: String,
    /// Blank takes "Camera 1" and on, or "Sound 1" for one with no picture.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub name: String,
    /// All video clips, or all sounds. More than one is a camera that was
    /// stopped and started.
    pub clips: Vec<AngleClip>,
    /// How the starts were found: `sound`, `timecode`, `created`, `start`,
    /// or `hand`, which a blank one is.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub sync: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub confidence: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drift_ppm: Option<f64>,
}

/// A clip of an angle, and when it starts on the clock all the angles
/// share. The earliest start becomes the multi-camera clip's own.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AngleClip {
    pub segment_id: SegmentId,
    pub start: Micros,
}

/// One cut of a cut list: `angle` shows from the timeline time `at` to the
/// next cut, or the clip's end.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AngleCut {
    pub at: Micros,
    pub angle: String,
    /// The id of the clip that starts there. Empty, one is made up.
    #[serde(default, skip_serializing_if = "SegmentId::is_empty")]
    pub segment_id: SegmentId,
}

/// Why a multi-camera request was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MulticamError {
    /// The clip is not a multi-camera clip.
    NotMulticam { clip: SegmentId },
    /// A multi-camera clip was asked for with `given` angles.
    AngleCount { given: usize },
    /// An angle's id is blank, or another angle's.
    AngleId { id: String },
    /// The angle has no clips.
    NoClips { angle: String },
    /// The clip is in two angles, or twice in one.
    ClipTwice { clip: SegmentId },
    /// The clip is not a video, a compound clip or a sound.
    NotFootage { clip: SegmentId },
    /// The angle has both pictures and sounds.
    MixedAngle { angle: String },
    /// The clip plays at another speed, on a curve or backwards.
    ClipSpeed { clip: SegmentId },
    /// The clip's own sound is on the clip `sound`, cut differently or
    /// played another way.
    SoundApart { clip: SegmentId, sound: SegmentId },
    /// The clip's own sound is on the clip `sound`, faded in a way the
    /// picture could only play by fading too.
    SoundFaded { clip: SegmentId, sound: SegmentId },
    /// No angle has a picture.
    NoPicture,
    /// A word for how an angle was placed, a confidence or a drift that is
    /// not one.
    AngleSync { angle: String },
    /// No angle has the id `id`; `angles` lists the ones there are.
    NoAngle { id: String, angles: String },
    /// The angle is only sound, so it cannot be shown.
    SoundOnly { angle: String },
    /// The angle has no sound to keep.
    Silent { angle: String },
    /// A cut list of `given` cuts.
    CutCount { given: usize },
    /// The cut at `at` does not come after the one before it.
    CutOrder { at: Micros },
    /// The cut at `at` is not inside the clip, which plays `from` to `to`.
    CutTime {
        at: Micros,
        from: Micros,
        to: Micros,
    },
    /// The cut at `at` falls inside a transition.
    CutTransition { at: Micros },
    /// The two clips are not one that was cut in two, in this order.
    Unjoined { left: SegmentId, right: SegmentId },
}

impl From<MulticamError> for EditError {
    fn from(error: MulticamError) -> Self {
        Self::Multicam(error)
    }
}

impl std::fmt::Display for MulticamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotMulticam { clip } => write!(
                f,
                "clip \"{clip}\" is not a multi-camera clip; make one with create_multicam"
            ),
            Self::AngleCount { given } => write!(
                f,
                "a multi-camera clip has 2 to {MAX_ANGLES} angles, and {given} came"
            ),
            Self::AngleId { id } if id.trim().is_empty() => {
                f.write_str("an angle's id is blank; give each angle its own id")
            }
            Self::AngleId { id } => write!(
                f,
                "two angles have the id \"{id}\"; give each angle its own id"
            ),
            Self::NoClips { angle } => write!(f, "angle \"{angle}\" has no clips"),
            Self::ClipTwice { clip } => write!(
                f,
                "clip \"{clip}\" is given twice; a clip belongs to one angle"
            ),
            Self::NotFootage { clip } => write!(
                f,
                "clip \"{clip}\" is not a video, a compound clip or a sound, so it cannot be an angle"
            ),
            Self::MixedAngle { angle } => write!(
                f,
                "angle \"{angle}\" has video clips and sounds; give a separate recording an angle of its own, and leave out a camera's own extracted sound, which goes in with the camera"
            ),
            Self::ClipSpeed { clip } => write!(
                f,
                "clip \"{clip}\" plays at another speed or backwards, so it cannot stay in step with the others; put it back to normal speed, and change the speed of the multi-camera clip after"
            ),
            Self::SoundApart { clip, sound } => write!(
                f,
                "clip \"{clip}\" has its sound on clip \"{sound}\", which is cut or played differently; recover_audio puts it back, or give \"{sound}\" an angle of its own"
            ),
            Self::SoundFaded { clip, sound } => write!(
                f,
                "clip \"{clip}\" has its sound on clip \"{sound}\", whose fade would fade the picture too; take that fade off, or give \"{sound}\" an angle of its own"
            ),
            Self::NoPicture => f.write_str("none of the angles has a picture"),
            Self::AngleSync { angle } => write!(
                f,
                "angle \"{angle}\": sync is sound, timecode, created, start or hand, confidence is 0 to 1, and drift_ppm is a number"
            ),
            Self::NoAngle { id, angles } => {
                write!(f, "no angle has the id \"{id}\"; the angles are {angles}")
            }
            Self::SoundOnly { angle } => write!(
                f,
                "angle \"{angle}\" is only sound, so it cannot be shown; set_multicam_sound makes it the one heard"
            ),
            Self::Silent { angle } => write!(f, "angle \"{angle}\" has no sound"),
            Self::CutCount { given } => write!(
                f,
                "a cut list has 1 to {MAX_ANGLE_CUTS} cuts, and {given} came"
            ),
            Self::CutOrder { at } => write!(
                f,
                "the cut at {} ({} s) does not come after the one before it; list the cuts in time order, one at a time",
                at.0,
                seconds(*at)
            ),
            Self::CutTime { at, from, to } => write!(
                f,
                "the cut at {} ({} s) is outside the clip, which plays from {} to {} ({} s to {} s)",
                at.0,
                seconds(*at),
                from.0,
                to.0,
                seconds(*from),
                seconds(*to)
            ),
            Self::CutTransition { at } => write!(
                f,
                "the cut at {} ({} s) falls inside a transition",
                at.0,
                seconds(*at)
            ),
            Self::Unjoined { left, right } => write!(
                f,
                "clips \"{left}\" and \"{right}\" cannot be joined: the first must end where the second starts, on the timeline and in the multi-camera clip, and both must have the same speed, volume and look"
            ),
        }
    }
}

/// The multi-camera material `segment` plays, with its angles and inside.
pub(super) fn cameras<'a>(
    draft: &'a Draft,
    segment: &Segment,
) -> Result<(&'a MaterialDraft, &'a Multicam, &'a Draft), EditError> {
    if let Some(MaterialRef::Draft(material)) = draft.materials.get(segment.material_id.as_str())
        && let (Some(multicam), Some(inside)) = (&material.multicam, material.draft.as_deref())
    {
        return Ok((material, multicam, inside));
    }
    Err(MulticamError::NotMulticam {
        clip: segment.id.clone(),
    }
    .into())
}

/// Refuse an `id` no angle has.
fn ensure_angle(multicam: &Multicam, id: &str) -> Result<(), EditError> {
    if multicam.angle(id).is_some() {
        return Ok(());
    }
    let ids: Vec<String> = multicam
        .angles
        .iter()
        .map(|angle| format!("\"{}\"", angle.id))
        .collect();
    Err(MulticamError::NoAngle {
        id: id.to_owned(),
        angles: ids.join(", "),
    }
    .into())
}

/// Refuse an `id` no angle has, and an angle with no picture to show.
fn ensure_shows(multicam: &Multicam, inside: &Draft, id: &str) -> Result<(), EditError> {
    ensure_angle(multicam, id)?;
    if multicam.has_picture(inside, id) {
        return Ok(());
    }
    Err(MulticamError::SoundOnly {
        angle: id.to_owned(),
    }
    .into())
}

/// Refuse an `id` no angle has, and an angle with no sound to keep.
fn ensure_sounds(multicam: &Multicam, inside: &Draft, id: &str) -> Result<(), EditError> {
    ensure_angle(multicam, id)?;
    if multicam.has_sound(inside, id) {
        return Ok(());
    }
    Err(MulticamError::Silent {
        angle: id.to_owned(),
    }
    .into())
}

/// An angle's name as it is kept: on one line, of a length a tile can show,
/// or the one its place gives it when `name` is blank.
fn angle_name(name: &str, place: usize, picture: bool) -> String {
    let words = name.split_whitespace().collect::<Vec<_>>().join(" ");
    if words.is_empty() {
        let kind = if picture { "Camera" } else { "Sound" };
        return format!("{kind} {}", place + 1);
    }
    let cut: String = words.chars().take(MAX_ANGLE_NAME).collect();
    cut.trim_end().to_owned()
}

/// What [`create_multicam`] is asked for.
pub struct NewMulticam<'a> {
    pub segment_id: &'a SegmentId,
    pub material_id: &'a MaterialId,
    pub angles: &'a [NewAngle],
    pub angle: Option<&'a str>,
    pub sound: Option<&'a str>,
    pub follow: bool,
}

/// Whether the angle's clips are pictures or sounds, once every one of them
/// is found to be a clip an angle can have.
fn check_angle(
    draft: &Draft,
    angle: &NewAngle,
    seen: &mut HashSet<SegmentId>,
) -> Result<bool, EditError> {
    let known = [
        "",
        Angle::BY_SOUND,
        Angle::BY_TIMECODE,
        Angle::BY_CREATED,
        Angle::AT_START,
        Angle::BY_HAND,
    ];
    if !known.contains(&angle.sync.as_str())
        || angle.confidence.is_some_and(|c| !(0.0..=1.0).contains(&c))
        || angle.drift_ppm.is_some_and(|ppm| !ppm.is_finite())
    {
        return Err(MulticamError::AngleSync {
            angle: angle.id.clone(),
        }
        .into());
    }
    let mut picture = None;
    for clip in &angle.clips {
        let id = &clip.segment_id;
        if !seen.insert(id.clone()) {
            return Err(MulticamError::ClipTwice { clip: id.clone() }.into());
        }
        let (track_index, segment_index) = locate(draft, id)?;
        let track = &draft.tracks[track_index];
        ensure_unlocked(track.attribute)?;
        let segment = &track.segments[segment_index];
        let shows = match draft.materials.get(segment.material_id.as_str()) {
            Some(MaterialRef::Video(_) | MaterialRef::Draft(_)) if is_picture_row(track) => true,
            Some(MaterialRef::Audio(_)) if track.kind == TrackType::Audio => false,
            _ => return Err(MulticamError::NotFootage { clip: id.clone() }.into()),
        };
        if picture.is_some_and(|picture| picture != shows) {
            return Err(MulticamError::MixedAngle {
                angle: angle.id.clone(),
            }
            .into());
        }
        picture = Some(shows);
        if segment.reverse
            || curve_points(draft, segment).is_some()
            || (timeline_speed(draft, segment) - 1.0).abs() > 1e-9
        {
            return Err(MulticamError::ClipSpeed { clip: id.clone() }.into());
        }
        if clip.start.0.unsigned_abs() > MAX_TIMELINE.unsigned_abs() {
            return Err(EditError::TooLong);
        }
    }
    picture.ok_or_else(|| {
        MulticamError::NoClips {
            angle: angle.id.clone(),
        }
        .into()
    })
}

/// Give each picture of `clips` whose sound was extracted to a clip of its
/// own that sound back, unless the sound is one of `clips` too. Left out of
/// the clip, it would play on where the picture was. The picture then
/// sounds as that clip did, with all that was done to it.
fn take_sounds_back(draft: &mut Draft, clips: &HashSet<SegmentId>) -> Result<(), EditError> {
    let pairs: Vec<_> = draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
        .filter(|pair| clips.contains(&pair.owner) && !clips.contains(&pair.dependent))
        .cloned()
        .collect();
    for pair in pairs {
        let (track, index) = locate(draft, &pair.owner)?;
        let picture = &draft.tracks[track].segments[index];
        if !super::extract::sound_for(draft, &pair.dependent, &picture.material_id) {
            continue;
        }
        let (sound_track, sound_index) = locate(draft, &pair.dependent)?;
        let row = &draft.tracks[sound_track];
        let sound = &row.segments[sound_index];
        if sound.target != picture.target
            || sound.source_range != picture.source_range
            || sound.reverse != picture.reverse
            || curve_points(draft, sound).is_some()
            || (timeline_speed(draft, sound) - 1.0).abs() > 1e-9
        {
            return Err(MulticamError::SoundApart {
                clip: pair.owner,
                sound: pair.dependent,
            }
            .into());
        }
        let silent = row.attribute.is_muted() || !sound.visible;
        let sound = sound.clone();
        let keys = if silent {
            Vec::new()
        } else {
            sounded_keys(draft, picture, &sound).ok_or_else(|| MulticamError::SoundFaded {
                clip: pair.owner.clone(),
                sound: pair.dependent.clone(),
            })?
        };
        // What is linked to the sound, such as captions heard from it, stays
        // on the timeline, as what is linked to the picture does: see
        // [`bring_along`].
        super::linkage::drop_pairs_where(draft, |other| other.owner == pair.dependent);
        super::extract::recover_audio(draft, &pair.owner)?;
        let (track, index) = locate(draft, &pair.owner)?;
        let picture = &mut draft.tracks[track].segments[index];
        picture.common_keyframes.retain(|group| !is_volume(group));
        picture.common_keyframes.extend(keys);
        picture.last_nonzero_volume = if sound.volume > 0.0 {
            sound.volume
        } else {
            sound.last_nonzero_volume
        };
        // Silenced on its row, it is silenced here, where it can be turned
        // up again.
        picture.volume = if silent { 0.0 } else { sound.volume };
        picture.is_tone_modify = sound.is_tone_modify;
        picture.normalize = sound.normalize;
        picture.fill_channel = sound.fill_channel;
        picture.voice = sound.voice;
        picture.clean_voice = sound.clean_voice;
    }
    Ok(())
}

/// The volume keys that make `picture` sound as `sound`, its extracted
/// sound, does. A fade fades a clip's picture with its sound, so one that
/// only the sound has becomes keys. `None` when keys cannot say it.
fn sounded_keys(
    draft: &Draft,
    picture: &Segment,
    sound: &Segment,
) -> Option<Vec<CommonKeyframeGroup>> {
    /// The types of fade that are not a straight ramp.
    const CURVED: [i32; 3] = [1, 3, 4];
    let keys = volume_keys(sound);
    let ramps = |fade: &MaterialAudioFade| {
        let (into, out) = (fade.fade_in_duration.0, fade.fade_out_duration.0);
        (into, out, fade.fade_type)
    };
    let (own, fade) = (fade_of(draft, picture), fade_of(draft, sound));
    if own.as_ref().map(ramps) == fade.as_ref().map(ramps) {
        return Some(keys);
    }
    let (Some(fade), None) = (fade, own) else {
        return None;
    };
    let (into, out, kind) = ramps(&fade);
    let (into, out) = (into.max(0), out.max(0));
    let length = sound.target.duration.0;
    if !keys.is_empty() || CURVED.contains(&kind) || into.saturating_add(out) > length {
        return None;
    }
    let mut points = Vec::new();
    if into > 0 {
        points.extend([(0, 0.0), (into, sound.volume)]);
    }
    if out > 0 {
        points.extend([(length - out, sound.volume), (length, 0.0)]);
    }
    points.dedup();
    let key = |(at, volume): (i64, f64)| CommonKeyframe {
        id: format!("{}:fade-{at}", sound.id),
        curve_type: "Line".to_owned(),
        time_offset: Micros(at),
        values: vec![volume],
        ..CommonKeyframe::default()
    };
    Some(vec![CommonKeyframeGroup {
        property_type: VOLUME_KEY.to_owned(),
        keyframe_list: points.into_iter().map(key).collect(),
        ..CommonKeyframeGroup::default()
    }])
}

/// Whether nothing on `row` plays while `segment` would.
fn has_room(row: &Track, segment: &Segment) -> bool {
    row.segments.iter().all(|other| {
        end(&other.target) <= segment.target.start.0 || end(&segment.target) <= other.target.start.0
    })
}

/// Put `segment` on one of `rows`: the one it was on, whose row without
/// clips is `home`, or a copy of that made for it when there is no room.
fn seat(rows: &mut Vec<Track>, home: &Track, segment: Segment) {
    let mut id = home.id.clone();
    let mut n = 2;
    loop {
        match rows.iter_mut().find(|row| row.id == id) {
            Some(row) if row.kind == home.kind && has_room(row, &segment) => {
                row.segments.push(segment);
                row.segments.sort_by_key(|clip| clip.target.start.0);
                return;
            }
            Some(_) => {}
            None => {
                let mut row = home.clone();
                row.id = id;
                row.segments = vec![segment];
                rows.insert(0, row);
                return;
            }
        }
        id = TrackId::new(format!("{}-{n}", home.id));
        n += 1;
    }
}

/// `row` with no clips on it.
fn without_clips(row: &Track) -> Track {
    // Field by field: a clone of the row would copy every clip on it first.
    Track {
        id: row.id.clone(),
        kind: row.kind.clone(),
        flag: row.flag,
        attribute: row.attribute,
        name: row.name.clone(),
        is_default_name: row.is_default_name,
        translated_to: row.translated_to.clone(),
        segments: Vec::new(),
        rest: row.rest.clone(),
    }
}

/// The lifted clips of `inside` laid out as angles: a row for each, with
/// every clip where the clock says. Returns the angles and how long they
/// play from the first start to the last end.
fn lay_out(
    inside: &mut Draft,
    material_id: &MaterialId,
    angles: &[NewAngle],
    pictures: &[bool],
) -> Result<(Vec<Angle>, i64), EditError> {
    let blended = super::transition::on_cuts(inside);
    let origin = angles
        .iter()
        .flat_map(|angle| &angle.clips)
        .map(|clip| clip.start.0)
        .min()
        .unwrap_or_default();
    let mut clips: HashMap<SegmentId, Segment> = HashMap::new();
    let picked: HashSet<&SegmentId> = angles
        .iter()
        .flat_map(|angle| &angle.clips)
        .map(|clip| &clip.segment_id)
        .collect();
    // What is left on the rows are the effect clips bound to the angles'.
    let mut riders: Vec<(Track, Segment)> = Vec::new();
    for row in std::mem::take(&mut inside.tracks) {
        let home = without_clips(&row);
        for segment in row.segments {
            if picked.contains(&segment.id) {
                clips.insert(segment.id.clone(), segment);
            } else {
                riders.push((home.clone(), segment));
            }
        }
    }
    let mut moved: HashMap<SegmentId, i64> = HashMap::new();
    let mut length = 0;
    let (mut picture_rows, mut sound_rows) = (Vec::new(), Vec::new());
    let mut made = Vec::with_capacity(angles.len());
    for (place, (angle, &picture)) in angles.iter().zip(pictures).enumerate() {
        let mut row = Track::main(format!("{material_id}-{}", angle.id));
        row.name = angle_name(&angle.name, place, picture);
        row.is_default_name = false;
        for clip in &angle.clips {
            let Some(mut segment) = clips.remove(&clip.segment_id) else {
                return Err(EditError::MissingSegment);
            };
            let start = clip.start.0 - origin;
            moved.insert(segment.id.clone(), start - segment.target.start.0);
            segment.target.start = Micros(start);
            length = length.max(end(&segment.target));
            row.segments.push(segment);
        }
        row.segments.sort_by_key(|segment| segment.target.start.0);
        ensure_apart(&row)?;
        made.push(Angle {
            id: angle.id.clone(),
            name: row.name.clone(),
            track: row.id.clone(),
            sync: if angle.sync.is_empty() {
                Angle::BY_HAND.to_owned()
            } else {
                angle.sync.clone()
            },
            confidence: angle.confidence,
            drift_ppm: angle.drift_ppm,
            rest: serde_json::Map::new(),
        });
        if picture {
            row.flag = TrackFlag::SubVideo;
            picture_rows.push(row);
        } else {
            row.kind = TrackType::Audio;
            sound_rows.push(row);
        }
    }
    // Opened, the inside reads as any draft: its lowest picture row is the
    // main one, with the sounds under it.
    if let Some(row) = picture_rows.last_mut() {
        row.flag = TrackFlag::None;
    }
    // Each effect goes where its clip went, on top. The part of one that
    // sticks out past every angle drew nothing, and goes.
    let mut rows: Vec<Track> = Vec::new();
    for (home, mut rider) in riders {
        let by = rider
            .bound_clip()
            .and_then(|clip| moved.get(&clip).copied())
            .unwrap_or_default();
        rider.target.start = Micros(rider.target.start.0.saturating_add(by));
        let (from, to) = (rider.target.start.0.max(0), end(&rider.target).min(length));
        if from >= to {
            continue;
        }
        if (from, to) != (rider.target.start.0, end(&rider.target)) {
            rider = super::trim::reach(inside, &rider, Micros(from), Micros(to))?;
        }
        seat(&mut rows, &home, rider);
    }
    rows.append(&mut picture_rows);
    rows.append(&mut sound_rows);
    let mut ids = HashSet::new();
    if let Some(twice) = rows.iter().find(|row| !ids.insert(row.id.as_str())) {
        return Err(EditError::TrackUsed {
            row: super::track::row_name(&twice.kind),
            main: false,
        });
    }
    inside.tracks = rows;
    inside.duration = Micros(length);
    super::transition::drop_parted(inside, &blended);
    Ok((made, length))
}

/// The angle heard when a request names none: one that is not turned all
/// the way down before one that is, one known to have sound before one that
/// may, a sound recorder that ran for most of what the longest did, then a
/// camera, then a recorder that would leave more of the clip silent. Then
/// the one placed most surely, then the first.
fn best_sound(multicam: &Multicam, inside: &Draft, angles: &[NewAngle]) -> Option<String> {
    // Turned up, known to sound, a recorder that ran for most of it, a
    // camera, and how surely placed.
    type Rank = (bool, bool, bool, bool, f64);
    let sounds = |angle: &&NewAngle| multicam.has_sound(inside, &angle.id);
    let most = angles
        .iter()
        .filter(sounds)
        .map(|angle| plays(multicam, inside, &angle.id))
        .max()
        .unwrap_or_default();
    let mut best: Option<(&NewAngle, Rank)> = None;
    let turned_up = |id: &str| {
        let row = multicam.angle(id).map(|angle| &angle.track);
        inside
            .tracks
            .iter()
            .filter(|track| Some(&track.id) == row)
            .flat_map(|track| &track.segments)
            .any(|clip| clip.volume > 0.0 || !volume_keys(clip).is_empty())
    };
    for angle in angles {
        if !sounds(&angle) {
            continue;
        }
        let recorder = !multicam.has_picture(inside, &angle.id);
        // One with no confidence is the clip the others were matched to.
        let sure = multicam.surely_sounds(inside, &angle.id);
        let rank = (
            turned_up(&angle.id),
            sure,
            recorder && plays(multicam, inside, &angle.id) >= most / 4 * 3,
            !recorder,
            angle.confidence.unwrap_or(1.0),
        );
        if best.is_none_or(|(_, than)| rank > than) {
            best = Some((angle, rank));
        }
    }
    best.map(|(angle, _)| angle.id.clone())
}

/// The links from a clip `request` makes an angle of to one that stays on
/// the timeline, before it is made. None for any other request.
pub(super) fn links_taken_in(draft: &Draft, request: &Request) -> Vec<LinkPair> {
    let Request::CreateMulticam { angles, .. } = request else {
        return Vec::new();
    };
    let taken: HashSet<&SegmentId> = angles
        .iter()
        .flat_map(|angle| &angle.clips)
        .map(|clip| &clip.segment_id)
        .collect();
    let pairs = super::linkage::pairs(draft);
    // A camera's own extracted sound goes in with it, and what is linked to
    // that is linked to the camera.
    let camera = |id: &SegmentId| {
        let own = pairs.iter().find(|pair| &pair.dependent == id);
        own.map_or(id, |pair| &pair.owner).clone()
    };
    pairs
        .iter()
        .filter(|pair| !taken.contains(&pair.dependent))
        .map(|pair| LinkPair {
            owner: if taken.contains(&pair.owner) {
                pair.owner.clone()
            } else {
                camera(&pair.owner)
            },
            dependent: pair.dependent.clone(),
        })
        .filter(|pair| taken.contains(&pair.owner))
        .collect()
}

/// Keep what was linked to the clips now inside the multi-camera clip
/// `segment_id` with them: captions, titles and sounds move as far as the
/// footage they were beside did, and are linked to the new clip.
///
/// `before` has the clips as they were and `links` is what
/// [`links_taken_in`] gave for them.
pub(super) fn bring_along(
    draft: &mut Draft,
    before: &super::linkage::Segments,
    segment_id: &SegmentId,
    links: &[LinkPair],
    settings: &LinkageSettings,
) -> Result<(), EditError> {
    if links.is_empty() {
        return Ok(());
    }
    let (track, index) = locate(draft, segment_id)?;
    let clip = &draft.tracks[track].segments[index];
    let from = clip.target.start.0;
    let (_, _, inside) = cameras(draft, clip)?;
    // How much later each angle's footage plays than it did.
    let later: HashMap<SegmentId, i64> = inside
        .tracks
        .iter()
        .flat_map(|row| &row.segments)
        .filter_map(|inner| {
            let was = before.get(&inner.id)?.target.start.0;
            Some((inner.id.clone(), from + inner.target.start.0 - was))
        })
        .collect();
    let mut moving = Vec::new();
    for pair in links {
        // A sound that went back into its camera is gone.
        let Ok((track, index)) = locate(draft, &pair.dependent) else {
            continue;
        };
        if settings.enabled && super::linkage::follow_allows(draft, &pair.dependent, settings) {
            let by = later.get(&pair.owner).copied().unwrap_or_default();
            let row = &draft.tracks[track];
            let packed = super::magnet::packs(draft.config.maintrack_adsorb, row);
            if by != 0 && !packed {
                ensure_unlocked(row.attribute)?;
                let mut segment = row.segments[index].clone();
                let start = segment.target.start.0.saturating_add(by);
                let to = end(&segment.target).saturating_add(by);
                segment.target.start = Micros(start);
                if start < 0 && to > 0 {
                    segment = super::trim::reach(draft, &segment, Micros(0), Micros(to))?;
                }
                if to > 0 {
                    moving.push((row.id.clone(), segment));
                }
            }
        }
        super::linkage::push_pair(
            draft,
            LinkPair {
                owner: segment_id.clone(),
                dependent: pair.dependent.clone(),
            },
        );
    }
    // Lifted together first: captions one after another make room for each
    // other.
    let ids: HashSet<SegmentId> = moving.iter().map(|(_, clip)| clip.id.clone()).collect();
    for row in &mut draft.tracks {
        row.segments.retain(|clip| !ids.contains(&clip.id));
    }
    moving.sort_by_key(|(_, clip)| clip.target.start.0);
    for (home, clip) in moving {
        settle(draft, &home, clip)?;
    }
    Ok(())
}

/// Put `segment` on the row `home`, or where another clip is in its way
/// there, as the captions of two cameras that heard the same words are, on
/// a copy of that row next to it.
fn settle(draft: &mut Draft, home: &TrackId, segment: Segment) -> Result<(), EditError> {
    let at = draft
        .tracks
        .iter()
        .position(|row| &row.id == home)
        .ok_or_else(|| EditError::missing_track(home))?;
    let like = without_clips(&draft.tracks[at]);
    let mut id = home.clone();
    let mut n = 2;
    loop {
        match draft.tracks.iter_mut().find(|row| row.id == id) {
            Some(row) => {
                let alike = (&row.kind, row.attribute) == (&like.kind, like.attribute);
                if alike && has_room(row, &segment) {
                    row.segments.push(segment);
                    row.segments.sort_by_key(|clip| clip.target.start.0);
                    return Ok(());
                }
            }
            None => {
                let mut row = like;
                row.id = id;
                if row.is_main() {
                    row.flag = TrackFlag::SubVideo;
                }
                row.segments = vec![segment];
                draft.tracks.insert(at, row);
                return Ok(());
            }
        }
        id = TrackId::new(format!("{home}-{n}"));
        n += 1;
    }
}

/// Where a multi-camera clip goes on the row `host` for the footage there to
/// keep its time: `ahead` before where the first of it started, which other
/// angles play before it. When that is before the timeline or something is
/// in the way, and on a row that packs, it takes the first one's place, and
/// the footage plays later.
fn place_for(draft: &Draft, host: usize, start: i64, ahead: i64, length: i64) -> i64 {
    let row = &draft.tracks[host];
    let early = start.saturating_sub(ahead);
    let clear = row.segments.iter().all(|other| {
        end(&other.target) <= early || early.saturating_add(length) <= other.target.start.0
    });
    if early >= 0 && clear && !super::magnet::packs(draft.config.maintrack_adsorb, row) {
        early
    } else {
        start
    }
}

/// Make one multi-camera clip of the clips `new` names, each at its place
/// on the clock they share. It goes on the video row nearest the main one
/// that any of them is on, with the first of them on that row where it was
/// when there is room for what plays before it (see [`place_for`]), and
/// covers all of them from the first start to the last end.
pub fn create_multicam(draft: &mut Draft, new: &NewMulticam<'_>) -> Result<(), EditError> {
    let angles = new.angles;
    if !(2..=MAX_ANGLES).contains(&angles.len()) {
        return Err(MulticamError::AngleCount {
            given: angles.len(),
        }
        .into());
    }
    let mut ids = HashSet::new();
    let mut clips = HashSet::new();
    let mut pictures = Vec::with_capacity(angles.len());
    for angle in angles {
        if angle.id.trim().is_empty() || !ids.insert(angle.id.as_str()) {
            return Err(MulticamError::AngleId {
                id: angle.id.clone(),
            }
            .into());
        }
        pictures.push(check_angle(draft, angle, &mut clips)?);
    }
    if !pictures.contains(&true) {
        return Err(MulticamError::NoPicture.into());
    }
    take_sounds_back(draft, &clips)?;
    let order: Vec<SegmentId> = angles
        .iter()
        .flat_map(|angle| &angle.clips)
        .map(|clip| clip.segment_id.clone())
        .collect();
    let starts: BTreeMap<usize, (i64, SegmentId)> = draft
        .tracks
        .iter()
        .enumerate()
        .filter(|(_, track)| is_picture_row(track))
        .filter_map(|(index, track)| {
            let picked = track.segments.iter().filter(|s| clips.contains(&s.id));
            let first = picked.min_by_key(|s| s.target.start.0)?;
            Some((index, (first.target.start.0, first.id.clone())))
        })
        .collect();
    let (host, (start, first)) = starts.last_key_value().ok_or(MulticamError::NoPicture)?;
    let (mut inside, lifted) = nest::lift(draft, &order, new.segment_id, new.material_id)?;
    let (made, length) = lay_out(&mut inside, new.material_id, angles, &pictures)?;
    let ahead =
        locate(&inside, first).map(|(row, at)| inside.tracks[row].segments[at].target.start.0)?;
    let start = place_for(draft, *host, *start, ahead, length);
    let mut multicam = Multicam {
        angles: made,
        sound: None,
        follow: new.follow,
        rest: serde_json::Map::new(),
    };
    if let Some(sound) = new.sound {
        ensure_sounds(&multicam, &inside, sound)?;
    }
    multicam.sound = new
        .sound
        .map(str::to_owned)
        .or_else(|| best_sound(&multicam, &inside, angles));
    let shows = match new.angle {
        Some(angle) => {
            ensure_shows(&multicam, &inside, angle)?;
            angle.to_owned()
        }
        None => longest(&multicam, &inside).ok_or(MulticamError::NoPicture)?,
    };
    // Only for a sound that was asked for: one picked here is left as it is.
    if new.sound.is_some() || new.follow {
        turn_up(&multicam, &mut inside);
    }
    multicam.mute_unheard(&mut inside);
    let mut material = MaterialDraft::compound(new.material_id.clone(), MULTICAM_NAME, inside);
    if let Some(inside) = material.draft.as_deref_mut() {
        MULTICAM_NAME.clone_into(&mut inside.name);
    }
    material.multicam = Some(multicam);
    let row = nest::put_in(
        draft,
        &lifted,
        Some(*host),
        new.segment_id,
        material,
        (start, length),
    );
    if let Some(segment) = draft.tracks[row]
        .segments
        .iter_mut()
        .find(|segment| &segment.id == new.segment_id)
    {
        segment.angle = Some(shows);
    }
    // A packed row makes room by itself.
    if super::magnet::packs(draft.config.maintrack_adsorb, &draft.tracks[row]) {
        return Ok(());
    }
    ensure_apart(&draft.tracks[row])
}

/// How long the clips of the angle `id` play, all together.
fn plays(multicam: &Multicam, inside: &Draft, id: &str) -> i64 {
    let row = multicam.angle(id).map(|angle| &angle.track);
    inside
        .tracks
        .iter()
        .filter(|track| Some(&track.id) == row)
        .flat_map(|track| &track.segments)
        .fold(0, |sum, clip| sum.saturating_add(clip.target.duration.0))
}

/// The angle whose pictures play longest, the first of those that tie.
fn longest(multicam: &Multicam, inside: &Draft) -> Option<String> {
    let mut best: Option<(&str, i64)> = None;
    for angle in &multicam.angles {
        if !multicam.has_picture(inside, &angle.id) {
            continue;
        }
        let plays = plays(multicam, inside, &angle.id);
        if best.is_none_or(|(_, than)| plays > than) {
            best = Some((&angle.id, plays));
        }
    }
    best.map(|(id, _)| id.to_owned())
}

/// Where the clip `segment_id` is, once it is found to be a multi-camera
/// clip on a row that is not locked.
pub(super) fn find_cut(draft: &Draft, segment_id: &SegmentId) -> Result<(usize, usize), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    cameras(draft, &track.segments[segment_index])?;
    ensure_unlocked(track.attribute)?;
    Ok((track_index, segment_index))
}

/// Show `angle` in the clip `segment_id`.
pub fn set_angle(draft: &mut Draft, segment_id: &SegmentId, angle: &str) -> Result<(), EditError> {
    let (track_index, segment_index) = find_cut(draft, segment_id)?;
    let (_, multicam, inside) = cameras(draft, &draft.tracks[track_index].segments[segment_index])?;
    ensure_shows(multicam, inside, angle)?;
    draft.tracks[track_index].segments[segment_index].angle = Some(angle.to_owned());
    Ok(())
}

/// Show `angle` from `at` to the end of the clip `segment_id`, cutting it
/// there. At the clip's first moment there is nothing to cut.
pub fn switch_angle(
    draft: &mut Draft,
    segment_id: &SegmentId,
    at: Micros,
    angle: &str,
    right_id: &SegmentId,
) -> Result<(), EditError> {
    let cut = AngleCut {
        at,
        angle: angle.to_owned(),
        segment_id: right_id.clone(),
    };
    cut_angles(draft, segment_id, std::slice::from_ref(&cut), false)
}

/// Cut the clip `segment_id` at each of `cuts` and show the angle each
/// names from there to the next. With `replace` the cuts it touches that
/// play on from one another are first joined into one clip again.
pub fn cut_angles(
    draft: &mut Draft,
    segment_id: &SegmentId,
    cuts: &[AngleCut],
    replace: bool,
) -> Result<(), EditError> {
    if !(1..=MAX_ANGLE_CUTS).contains(&cuts.len()) {
        return Err(MulticamError::CutCount { given: cuts.len() }.into());
    }
    if let Some(pair) = cuts.windows(2).find(|pair| pair[0].at.0 >= pair[1].at.0) {
        return Err(MulticamError::CutOrder { at: pair[1].at }.into());
    }
    let (track_index, segment_index) = find_cut(draft, segment_id)?;
    let clip = &draft.tracks[track_index].segments[segment_index];
    let (_, multicam, inside) = cameras(draft, clip)?;
    let mut shown = HashSet::new();
    for cut in cuts {
        if shown.insert(cut.angle.as_str()) {
            ensure_shows(multicam, inside, &cut.angle)?;
        }
    }
    let segment_index = if replace {
        join_cuts(draft, track_index, segment_index)?
    } else {
        segment_index
    };
    let clip = &draft.tracks[track_index].segments[segment_index];
    let (from, to) = (clip.target.start, Micros(end(&clip.target)));
    let windows = super::split::windows(draft, track_index);
    for cut in cuts {
        let at = cut.at;
        if at.0 < from.0 || at.0 >= to.0 {
            return Err(MulticamError::CutTime { at, from, to }.into());
        }
        if at != from && super::split::in_window(&windows, at) {
            return Err(MulticamError::CutTransition { at }.into());
        }
    }
    let (first, cuts) = match cuts.split_first() {
        Some((first, rest)) if first.at == from => (Some(first), rest),
        _ => (None, cuts),
    };
    let ids = new_ids(draft, segment_id, cuts)?;
    cut_all(draft, (track_index, segment_index), cuts, &ids)?;
    if let Some(first) = first {
        draft.tracks[track_index].segments[segment_index].angle = Some(first.angle.clone());
    }
    let mut pieces = vec![(from.0, segment_id.clone())];
    pieces.extend(cuts.iter().zip(ids).map(|(cut, id)| (cut.at.0, id)));
    hand_on(draft, &HashSet::from([segment_id.clone()]), &pieces);
    Ok(())
}

/// Cut the clip at `place`, a row and a clip on it, at each of `cuts`. The
/// pieces after the first have the ids `ids` and show the cuts' angles.
///
/// The clip waits at the end of its row while it is cut, with the pieces
/// done before it. Cut where it is, each piece would push all the later
/// ones along, millions of moves for a long list.
fn cut_all(
    draft: &mut Draft,
    (track_index, segment_index): (usize, usize),
    cuts: &[AngleCut],
    ids: &[SegmentId],
) -> Result<(), EditError> {
    let row = &mut draft.tracks[track_index].segments;
    // The later clips go first, as cutting one may ask what others use.
    let later = row.len() - segment_index - 1;
    row[segment_index..].rotate_left(1);
    // From the last back, so each cut is measured from the clip's own
    // start and no rounding adds up along a long list.
    for (cut, id) in cuts.iter().zip(ids).rev() {
        let last = draft.tracks[track_index].segments.len() - 1;
        super::split::cut_at(draft, track_index, last, cut.at, id)?;
        let row = &mut draft.tracks[track_index].segments;
        row[last + 1].angle = Some(cut.angle.clone());
        row.swap(last, last + 1);
    }
    // Later clips, then the pieces from the last back: turned round, the
    // pieces come first and in order, and the later clips are turned back.
    let row = &mut draft.tracks[track_index].segments[segment_index..];
    row.reverse();
    let pieces = row.len() - later;
    row[pieces..].reverse();
    Ok(())
}

/// An id for the clip each of `cuts` starts: its own, or one made from the
/// clip's.
fn new_ids(
    draft: &Draft,
    segment_id: &SegmentId,
    cuts: &[AngleCut],
) -> Result<Vec<SegmentId>, EditError> {
    let mut used: HashSet<SegmentId> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .map(|segment| segment.id.clone())
        .collect();
    for cut in cuts.iter().filter(|cut| !cut.segment_id.is_empty()) {
        if !used.insert(cut.segment_id.clone()) {
            return Err(EditError::duplicate_segment(cut.segment_id.as_str()));
        }
    }
    let mut n = 0;
    let mut made = || loop {
        n += 1;
        let id = SegmentId::new(format!("{segment_id}-cut-{n}"));
        if !used.contains(&id) {
            return id;
        }
    };
    Ok(cuts
        .iter()
        .map(|cut| {
            if cut.segment_id.is_empty() {
                made()
            } else {
                cut.segment_id.clone()
            }
        })
        .collect())
}

/// Point what named one of the clips `were` at one of `pieces`, the clips
/// now in their place by when they start. See [`hand_all_on`].
pub(super) fn hand_on(draft: &mut Draft, were: &HashSet<SegmentId>, pieces: &[(i64, SegmentId)]) {
    hand_all_on(draft, |id| were.contains(id).then_some(pieces));
}

/// Point what named a clip that is gone at one of the clips now in its
/// place, which `pieces` gives by when they start, or `None` for a clip that
/// is still there: links, effects and mattes follow the piece on screen when
/// they begin. Cutting between angles moves nothing, so a linked title or
/// song stays whole where it is.
///
/// It goes over the project once, however many clips are gone.
pub(super) fn hand_all_on<'a>(
    draft: &mut Draft,
    pieces: impl Fn(&SegmentId) -> Option<&'a [(i64, SegmentId)]>,
) {
    let at = |pieces: &'a [(i64, SegmentId)], time: i64| -> Option<&'a SegmentId> {
        let after = pieces.partition_point(|(start, _)| *start <= time);
        pieces.get(after.saturating_sub(1)).map(|(_, id)| id)
    };
    let linked = draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
        .any(|pair| pieces(&pair.owner).is_some() || pieces(&pair.dependent).is_some());
    if linked {
        let starts: HashMap<&SegmentId, i64> = draft
            .tracks
            .iter()
            .flat_map(|track| &track.segments)
            .map(|segment| (&segment.id, segment.target.start.0))
            .collect();
        for relationship in &mut draft.relationships {
            if relationship.kind != "linkage" {
                continue;
            }
            for pair in &mut relationship.id_to_id {
                if let Some((_, first)) = pieces(&pair.dependent).and_then(<[_]>::first) {
                    pair.dependent = first.clone();
                }
                if let Some(pieces) = pieces(&pair.owner) {
                    let start = starts.get(&pair.dependent).copied().unwrap_or_default();
                    if let Some(piece) = at(pieces, start) {
                        pair.owner = piece.clone();
                    }
                }
            }
            let mut seen = HashSet::new();
            relationship
                .id_to_id
                .retain(|pair| seen.insert((pair.owner.clone(), pair.dependent.clone())));
        }
    }
    for segment in draft.tracks.iter_mut().flat_map(|row| &mut row.segments) {
        let start = segment.target.start.0;
        let bound = segment.bound_clip();
        if let Some(piece) = bound
            .and_then(|clip| pieces(&clip))
            .and_then(|pieces| at(pieces, start))
        {
            segment.bind_to(Some(piece));
        }
        if let Some(matte) = segment.matte.as_mut()
            && let Some(piece) = pieces(&matte.source).and_then(|pieces| at(pieces, start))
        {
            matte.source = piece.clone();
        }
    }
}

/// The places on `row` of the clips that were one with the clip at
/// `place` before it was cut: the first and the last.
fn run_around(draft: &Draft, row: &[Segment], place: usize) -> (usize, usize) {
    let (mut first, mut last) = (place, place);
    while first > 0 && plays_on(draft, &row[first - 1], &row[first]) {
        first -= 1;
    }
    while last + 1 < row.len() && plays_on(draft, &row[last], &row[last + 1]) {
        last += 1;
    }
    (first, last)
}

/// The cuts of a multi-camera clip that were one clip with the cut
/// `segment_id`, itself among them, in time order: the ones a cut list
/// with `replace` starts over from. Empty for any other clip.
#[must_use]
pub fn cut_run(draft: &Draft, segment_id: &SegmentId) -> Vec<SegmentId> {
    let Ok((track_index, segment_index)) = locate(draft, segment_id) else {
        return Vec::new();
    };
    let mut row = draft.tracks[track_index].segments.clone();
    if cameras(draft, &row[segment_index]).is_err() {
        return Vec::new();
    }
    row.sort_by_key(|segment| segment.target.start.0);
    let Some(place) = row.iter().position(|segment| &segment.id == segment_id) else {
        return Vec::new();
    };
    let (first, last) = run_around(draft, &row, place);
    row[first..=last]
        .iter()
        .map(|segment| segment.id.clone())
        .collect()
}

/// The nearest cut beside those of [`cut_run`] that was made in the same
/// clip and changed since, so the clip cannot be one again: the later of its
/// two clips, which starts at the cut. `None` when nothing is in the way.
#[must_use]
pub fn changed_cut(draft: &Draft, segment_id: &SegmentId) -> Option<SegmentId> {
    let (track_index, segment_index) = locate(draft, segment_id).ok()?;
    cameras(draft, &draft.tracks[track_index].segments[segment_index]).ok()?;
    let mut row: Vec<&Segment> = draft.tracks[track_index].segments.iter().collect();
    row.sort_by_key(|segment| segment.target.start.0);
    let place = row.iter().position(|segment| &segment.id == segment_id)?;
    let (mut first, mut last) = (place, place);
    while last + 1 < row.len() && plays_on(draft, row[last], row[last + 1]) {
        last += 1;
    }
    while first > 0 && plays_on(draft, row[first - 1], row[first]) {
        first -= 1;
    }
    let after = (last + 1 < row.len()).then(|| (row[last], row[last + 1]));
    let before = (first > 0).then(|| (row[first - 1], row[first]));
    let mut beside = after.into_iter().chain(before);
    beside
        .find(|(left, right)| cut_from_one(left, right))
        .map(|(_, right)| right.id.clone())
}

/// Whether `right` was cut off the end of `left`, whatever was done to
/// either since: they touch, and play the same media up to and from one
/// moment, in the order they are in or, turned round, the other.
fn cut_from_one(left: &Segment, right: &Segment) -> bool {
    let (Some(a), Some(b)) = (&left.source_range, &right.source_range) else {
        return false;
    };
    let meet = |from: &TimeRange, to: &TimeRange| (to.start.0 - end(from)).abs() <= 1;
    left.material_id == right.material_id
        && end(&left.target) == right.target.start.0
        && (meet(a, b) || meet(b, a))
}

/// Take the cut between the clips `left_id` and `right_id` out.
pub fn join_two(
    draft: &mut Draft,
    left_id: &SegmentId,
    right_id: &SegmentId,
) -> Result<(), EditError> {
    let (track_index, _) = find_cut(draft, left_id)?;
    let (right_track, _) = find_cut(draft, right_id)?;
    let row = &mut draft.tracks[track_index].segments;
    row.sort_by_key(|segment| segment.target.start.0);
    let left = row.iter().position(|segment| &segment.id == left_id);
    let row = &draft.tracks[track_index].segments;
    match left {
        Some(left)
            if right_track == track_index
                && row.get(left + 1).is_some_and(|right| {
                    &right.id == right_id && plays_on(draft, &row[left], right)
                }) =>
        {
            join_places(draft, track_index, left, left + 1, left)?;
            Ok(())
        }
        _ => Err(MulticamError::Unjoined {
            left: left_id.clone(),
            right: right_id.clone(),
        }
        .into()),
    }
}

/// Join the clip at `track_index`, `segment_index` with the ones it touches
/// on either side that play on from it with the same look, as they were
/// before they were cut. The joined clip keeps its id, and the first one's
/// angle. Returns its place on the row.
fn join_cuts(
    draft: &mut Draft,
    track_index: usize,
    segment_index: usize,
) -> Result<usize, EditError> {
    draft.tracks[track_index]
        .segments
        .sort_by_key(|segment| segment.target.start.0);
    let (first, last) = run_around(draft, &draft.tracks[track_index].segments, segment_index);
    if first < last {
        join_places(draft, track_index, first, last, segment_index)?;
    }
    Ok(first)
}

/// Join the clips from `first` to `last` on the row `track_index`, which is
/// in time order and where each plays on from the one before it. The joined
/// clip is at `first`, with the id of the one at `kept`.
fn join_places(
    draft: &mut Draft,
    track_index: usize,
    first: usize,
    last: usize,
    kept: usize,
) -> Result<(), EditError> {
    let row = &draft.tracks[track_index].segments;
    let run: Vec<Segment> = row[first..=last].to_vec();
    let start = run[0].target.start.0;
    let length = end(&run[run.len() - 1].target) - start;
    let mut joined = run[0].clone();
    joined.id = row[kept].id.clone();
    joined.target = TimeRange::new(start, length);
    let sources = || run.iter().filter_map(|piece| piece.source_range.as_ref());
    if let (Some(from), Some(to)) = (
        sources().map(|source| source.start.0).min(),
        sources().map(end).max(),
    ) {
        // The rounded lengths may add up to a microsecond past the footage.
        let plays = cameras(draft, &joined).map_or(to, |(_, _, inside)| length_of(inside));
        let to = if to - plays == 1 { plays } else { to };
        joined.source_range = Some(TimeRange::new(from, to - from));
    }
    let transitions = |draft: &Draft, id: &MaterialId| {
        matches!(
            draft.materials.get(id.as_str()),
            Some(MaterialRef::Transition(_))
        )
    };
    // The transition out of the last one still leads to the next clip.
    joined
        .extra_material_refs
        .retain(|id| !transitions(draft, id));
    let out = run[run.len() - 1].extra_material_refs.iter();
    joined
        .extra_material_refs
        .extend(out.filter(|id| transitions(draft, id)).cloned());
    let curve = join_curves(draft, &run, start, length);
    draft.tracks[track_index].segments.drain(first..=last);
    draft.tracks[track_index]
        .segments
        .insert(first, joined.clone());
    let later: Vec<(Segment, i64)> = run[1..]
        .iter()
        .map(|piece| (piece.clone(), piece.target.start.0 - start))
        .collect();
    super::mark::join_time_marks(draft, track_index, first, &later)?;
    if let Some((id, points)) = curve {
        let id = super::own::own(draft, track_index, first, &id)?;
        if let Some(curve) = draft
            .materials
            .speeds
            .iter_mut()
            .find(|speed| speed.id == id)
            .and_then(|speed| speed.curve_speed.as_mut())
        {
            curve.speed_points = points;
        }
    }
    // What only the joined clips used goes with them.
    let used: HashSet<MaterialId> = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .flat_map(|segment| &segment.extra_material_refs)
        .cloned()
        .collect();
    let left: HashSet<&MaterialId> = run
        .iter()
        .flat_map(|piece| &piece.extra_material_refs)
        .filter(|id| !used.contains(*id))
        .collect();
    for id in left {
        draft.materials.remove(id.as_str());
    }
    let were = run.iter().map(|piece| piece.id.clone()).collect();
    hand_on(draft, &were, &[(start, joined.id)]);
    Ok(())
}

/// Whether `right` starts where `left` ends, on the timeline and in what it
/// plays, and looks the same: one clip that was cut in two.
fn plays_on(draft: &Draft, left: &Segment, right: &Segment) -> bool {
    left.material_id == right.material_id
        && runs_on(draft, left, right)
        && same_look(draft, left, right)
}

/// Whether `right`, which plays the same media as `left`, starts where that
/// ends, on the timeline and in the media, with the speed unbroken.
pub(super) fn runs_on(draft: &Draft, left: &Segment, right: &Segment) -> bool {
    if end(&left.target) != right.target.start.0 || left.reverse != right.reverse {
        return false;
    }
    let (Some(before), Some(after)) = (&left.source_range, &right.source_range) else {
        return false;
    };
    // A cut's length is rounded to a microsecond on each side of it.
    let gap = if left.plays_backward(&draft.materials) {
        before.start.0.saturating_sub(end(after))
    } else {
        after.start.0.saturating_sub(end(before))
    };
    if gap.abs() > 1 {
        return false;
    }
    match (curve_points(draft, left), curve_points(draft, right)) {
        (None, None) => true,
        (Some((_, a)), Some((_, b))) => {
            let (out, into) = (speed_at(a, 1.0), speed_at(b, 0.0));
            (out - into).abs() <= 1e-6 * out.abs().max(into.abs())
        }
        _ => false,
    }
}

/// How fast the curve `points` plays at the share `x` of its clip.
fn speed_at(mut points: Vec<SpeedPoint>, x: f64) -> f64 {
    points.sort_by(|a, b| a.x.total_cmp(&b.x));
    cutlass_model::curve_speed_at(&points, x)
}

/// Whether two clips are the same but for their place, their angle, the
/// transitions out of them, their markers and their part of a speed curve.
fn same_look(draft: &Draft, left: &Segment, right: &Segment) -> bool {
    let looks = |segment: &Segment| -> Vec<MaterialId> {
        let curve = curve_points(draft, segment).map(|(id, _)| id);
        let marks = super::mark::time_mark_ids(&draft.materials, segment);
        segment
            .extra_material_refs
            .iter()
            .filter(|id| Some(*id) != curve.as_ref() && !marks.contains(id))
            .filter(|id| {
                !matches!(
                    draft.materials.get(id.as_str()),
                    Some(MaterialRef::Transition(_))
                )
            })
            .cloned()
            .collect()
    };
    let (a, b) = (looks(left), looks(right));
    let same = a.len() == b.len()
        && a.iter()
            .zip(&b)
            .all(|(a, b)| a == b || nest::same_material(&draft.materials, a, b));
    if !same {
        return false;
    }
    let mut other = right.clone();
    // Both halves keep every key, on the moment it was set on.
    cutlass_model::shift_keys(
        &mut other,
        right.target.start.0.saturating_sub(left.target.start.0),
    );
    other.id.clone_from(&left.id);
    other.target.clone_from(&left.target);
    other.source_range.clone_from(&left.source_range);
    other.angle.clone_from(&left.angle);
    other
        .extra_material_refs
        .clone_from(&left.extra_material_refs);
    &other == left
}

/// The speed curve of the clips of `run` as one curve over all of them, and
/// the material to keep it in. `None` when they play at a steady speed.
pub(super) fn join_curves(
    draft: &Draft,
    run: &[Segment],
    start: i64,
    length: i64,
) -> Option<(MaterialId, Vec<SpeedPoint>)> {
    let (id, _) = curve_points(draft, &run[0])?;
    #[allow(clippy::cast_precision_loss)]
    let share = |micros: i64| micros as f64 / length as f64;
    // Each point, and whether it is only there because of a cut.
    let mut all: Vec<(f64, f64, bool)> = Vec::new();
    for piece in run {
        let (_, mut points) = curve_points(draft, piece)?;
        points.sort_by(|a, b| a.x.total_cmp(&b.x));
        let from = share(piece.target.start.0 - start);
        let width = share(piece.target.duration.0);
        let edge = |x: f64| cutlass_model::curve_speed_at(&points, x);
        if all.is_empty() {
            all.push((from, edge(0.0), false));
        }
        all.extend(
            points
                .iter()
                .filter(|point| point.x > 0.0 && point.x < 1.0)
                .map(|point| (from + point.x * width, point.y, false)),
        );
        all.push((from + width, edge(1.0), true));
    }
    if let Some(last) = all.last_mut() {
        last.2 = false;
    }
    let mut kept: Vec<(f64, f64)> = Vec::new();
    for (index, &(x, y, cut)) in all.iter().enumerate() {
        // A cut in a straight stretch left a point the line has anyway.
        if cut
            && let (Some(&(left_x, left_y)), Some(&(right_x, right_y, _))) =
                (kept.last(), all.get(index + 1))
            && right_x > left_x
        {
            let line = left_y + (right_y - left_y) * (x - left_x) / (right_x - left_x);
            if (line - y).abs() <= 1e-9 * y.abs() {
                continue;
            }
        }
        kept.push((x, y));
    }
    let points = kept
        .into_iter()
        .map(|(x, y)| SpeedPoint {
            x,
            y,
            rest: serde_json::Map::new(),
        })
        .collect();
    Some((id, points))
}

/// [`clip_copies`], with a check that the cuts of each may change.
fn copies_of(draft: &Draft, material: &MaterialDraft) -> Result<Vec<MaterialId>, EditError> {
    let ids = clip_copies(draft, material);
    for track in &draft.tracks {
        if track.segments.iter().any(|s| ids.contains(&s.material_id)) {
            ensure_unlocked(track.attribute)?;
        }
    }
    Ok(ids)
}

/// The materials whose cuts are cuts of the clip that plays `material`:
/// itself, and the copies made of it when one cut was cropped alone.
pub(super) fn clip_copies(draft: &Draft, material: &MaterialDraft) -> Vec<MaterialId> {
    let angles = material.multicam.as_ref().map(|multicam| &multicam.angles);
    draft
        .materials
        .drafts
        .iter()
        .filter(|other| {
            other.id == material.id
                || (!material.combination_id.is_empty()
                    && other.combination_id == material.combination_id
                    && other.multicam.as_ref().map(|multicam| &multicam.angles) == angles)
        })
        .map(|other| other.id.clone())
        .collect()
}

/// Change the angles of each material of `ids`, and mark on its rows which
/// sound is kept.
fn change(
    draft: &mut Draft,
    ids: &[MaterialId],
    mut change: impl FnMut(&mut Multicam, &mut Draft),
) {
    for material in &mut draft.materials.drafts {
        if ids.contains(&material.id)
            && let (Some(multicam), Some(inside)) =
                (material.multicam.as_mut(), material.draft.as_deref_mut())
        {
            change(multicam, inside);
            multicam.mute_unheard(inside);
        }
    }
}

/// Turn the angles `multicam` is asked to sound back up where all of their
/// sound is at volume 0, as muting the videos of a sync leaves it: the one
/// kept, or with `follow` each one with a picture.
fn turn_up(multicam: &Multicam, inside: &mut Draft) {
    let heard: Vec<TrackId> = if multicam.follow {
        let angles = multicam.rows_played(inside).into_iter();
        angles
            .filter(|angle| angle.picture && angle.turned_down)
            .map(|angle| angle.row.id.clone())
            .collect()
    } else {
        multicam
            .kept_sound(inside)
            .filter(|angle| multicam.turned_down(inside, &angle.id))
            .map(|angle| angle.track.clone())
            .into_iter()
            .collect()
    };
    let rows = inside.tracks.iter_mut();
    for clip in rows
        .filter(|row| heard.contains(&row.id))
        .flat_map(|row| &mut row.segments)
    {
        clip.common_keyframes.retain(|group| !is_volume(group));
        clip.volume = if clip.last_nonzero_volume > 0.0 {
            clip.last_nonzero_volume
        } else {
            1.0
        };
    }
}

/// Hear `angle` under every cut of the clip `segment_id`, or with `follow`
/// the sound of the angle each cut shows. `None` keeps the angle there is.
/// One that is then heard and was turned down to nothing is turned back up.
pub fn set_multicam_sound(
    draft: &mut Draft,
    segment_id: &SegmentId,
    angle: Option<&str>,
    follow: bool,
) -> Result<(), EditError> {
    let (track_index, segment_index) = find_cut(draft, segment_id)?;
    let clip = &draft.tracks[track_index].segments[segment_index];
    let (material, multicam, inside) = cameras(draft, clip)?;
    if let Some(angle) = angle {
        ensure_sounds(multicam, inside, angle)?;
    }
    let ids = copies_of(draft, material)?;
    change(draft, &ids, |multicam, inside| {
        if let Some(angle) = angle {
            multicam.sound = Some(angle.to_owned());
        }
        multicam.follow = follow;
        turn_up(multicam, inside);
    });
    Ok(())
}

/// Name an angle of the clip `segment_id`. A blank name goes back to the
/// one its place gives it.
pub fn rename_angle(
    draft: &mut Draft,
    segment_id: &SegmentId,
    angle: &str,
    name: &str,
) -> Result<(), EditError> {
    let (track_index, segment_index) = find_cut(draft, segment_id)?;
    let clip = &draft.tracks[track_index].segments[segment_index];
    let (material, multicam, _) = cameras(draft, clip)?;
    ensure_angle(multicam, angle)?;
    let ids = copies_of(draft, material)?;
    change(draft, &ids, |multicam, inside| {
        let picture = multicam.has_picture(inside, angle);
        let found = multicam.angles.iter_mut().enumerate();
        for (place, angle) in found.filter(|(_, other)| other.id == angle) {
            angle.name = angle_name(name, place, picture);
            if let Some(row) = inside.tracks.iter_mut().find(|row| row.id == angle.track) {
                row.name.clone_from(&angle.name);
                row.is_default_name = false;
            }
        }
    });
    Ok(())
}

/// Play `angle` of the clip `segment_id` `by` later, or earlier below 0,
/// than it did beside the others. What the other angles show in every cut
/// stays, and no cut moves.
pub fn slide_angle(
    draft: &mut Draft,
    segment_id: &SegmentId,
    angle: &str,
    by: Micros,
) -> Result<(), EditError> {
    let (track_index, segment_index) = find_cut(draft, segment_id)?;
    let clip = &draft.tracks[track_index].segments[segment_index];
    let (material, multicam, _) = cameras(draft, clip)?;
    ensure_angle(multicam, angle)?;
    if by.0.unsigned_abs() > MAX_TIMELINE.unsigned_abs() {
        return Err(EditError::TooLong);
    }
    let ids = copies_of(draft, material)?;
    if by.0 == 0 {
        return Ok(());
    }
    for id in ids {
        slide_in(draft, &id, angle, by.0)?;
    }
    Ok(())
}

/// [`slide_angle`] in one material.
fn slide_in(
    draft: &mut Draft,
    material_id: &MaterialId,
    angle: &str,
    by: i64,
) -> Result<(), EditError> {
    // The first inside time any cut of the clip plays.
    let first_played = draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .filter(|segment| &segment.material_id == material_id)
        .map(|segment| segment.source_range.as_ref().map_or(0, |s| s.start.0))
        .min();
    let Some(material) = draft
        .materials
        .drafts
        .iter_mut()
        .find(|material| &material.id == material_id)
    else {
        return Err(EditError::MissingMaterial);
    };
    let (Some(multicam), Some(inside)) =
        (material.multicam.as_mut(), material.draft.as_deref_mut())
    else {
        return Err(EditError::MissingMaterial);
    };
    let Some(angle) = multicam.angles.iter_mut().find(|other| other.id == angle) else {
        return Ok(());
    };
    let Some(row) = inside.tracks.iter_mut().find(|row| row.id == angle.track) else {
        return Ok(());
    };
    ensure_unlocked(row.attribute)?;
    let mut slid = HashSet::new();
    for segment in &mut row.segments {
        segment.target.start = Micros(segment.target.start.0.saturating_add(by));
        slid.insert(segment.id.clone());
    }
    angle.sync = Angle::BY_HAND.to_owned();
    angle.confidence = None;
    // The effects bound to its clips go along.
    let mut riders = Vec::new();
    for row in &mut inside.tracks {
        let rides = |s: &Segment| s.bound_clip().is_some_and(|clip| slid.contains(&clip));
        if !row.segments.iter().any(rides) {
            continue;
        }
        ensure_unlocked(row.attribute)?;
        let home = without_clips(row);
        let (going, staying) = row.segments.drain(..).partition(rides);
        row.segments = staying;
        riders.extend(
            going
                .into_iter()
                .map(|rider: Segment| (home.clone(), rider)),
        );
    }
    let homes: HashSet<TrackId> = riders.iter().map(|(home, _)| home.id.clone()).collect();
    for (home, mut rider) in riders {
        rider.target.start = Micros(rider.target.start.0.saturating_add(by));
        seat(&mut inside.tracks, &home, rider);
    }
    inside
        .tracks
        .retain(|row| !row.segments.is_empty() || !homes.contains(&row.id));
    // The inside starts at 0: the whole of it moves, and every cut plays
    // it from as much later, so only this angle changed. Room an earlier
    // slide opened at the start closes again when no cut plays it.
    let clips = || inside.tracks.iter().flat_map(|row| &row.segments);
    let first = clips().map(|clip| clip.target.start.0).min().unwrap_or(0);
    let shift = if first < 0 {
        first.saturating_neg()
    } else {
        -first.min(first_played.unwrap_or(first).max(0))
    };
    if shift != 0 {
        for clip in inside.tracks.iter_mut().flat_map(|row| &mut row.segments) {
            clip.target.start = Micros(clip.target.start.0.saturating_add(shift));
        }
        super::mark::shift_ruler(inside, shift);
    }
    inside.duration = Micros(length_of(inside));
    if shift == 0 {
        return Ok(());
    }
    for segment in draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
    {
        if &segment.material_id != material_id {
            continue;
        }
        if let Some(source) = segment.source_range.as_mut() {
            source.start = Micros(source.start.0.saturating_add(shift));
        } else {
            let length = map_timeline_to_source(segment.target.duration.0, segment.speed)?;
            segment.source_range = Some(TimeRange::new(shift, length));
        }
    }
    Ok(())
}

/// Bring the angles of `material_id` in line with an inside that was just
/// stored in place of `old`: a clip dragged off its angle's row goes back on
/// it, and an angle with no clip left goes, with the cuts on it showing the
/// first angle. With no angle left it is a plain compound clip.
pub(super) fn keep_angles(draft: &mut Draft, material_id: &MaterialId, old: Option<&Draft>) {
    let Some(material) = draft
        .materials
        .drafts
        .iter_mut()
        .find(|material| &material.id == material_id)
    else {
        return;
    };
    let (Some(multicam), Some(inside)) =
        (material.multicam.as_mut(), material.draft.as_deref_mut())
    else {
        return;
    };
    if let Some(old) = old {
        put_back::put_back(old, inside, multicam);
    }
    let full = inside.tracks.iter().filter(|row| !row.segments.is_empty());
    let rows: HashSet<&TrackId> = full.map(|row| &row.id).collect();
    multicam.angles.retain(|angle| rows.contains(&angle.track));
    if multicam
        .sound
        .as_deref()
        .is_some_and(|sound| multicam.angle(sound).is_none())
    {
        multicam.sound = None;
    }
    multicam.mute_unheard(inside);
    let left: HashSet<&str> = multicam.angles.iter().map(|a| a.id.as_str()).collect();
    for segment in draft
        .tracks
        .iter_mut()
        .flat_map(|track| &mut track.segments)
    {
        if &segment.material_id == material_id
            && segment
                .angle
                .as_deref()
                .is_some_and(|id| !left.contains(id))
        {
            segment.angle = None;
        }
    }
    if left.is_empty() {
        material.multicam = None;
    }
}

#[cfg(test)]
mod tests;
