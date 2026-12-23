//! A multi-camera clip: a compound clip whose inside has one row for each
//! angle, all on one clock.
//!
//! `cutlass_multicam` on the compound's material names the angles and says
//! whose sound is heard, and `cutlass_angle` on each clip of it says which
//! angle that clip shows. An angle's offset is where its clips sit on its
//! row, so it is not stored a second time. A row no angle names, such as a
//! title's, plays with every angle. Both keys are the app's own: an older
//! build opens the clip as a plain compound and keeps them.
//!
//! [`PlayedRows`] is the one place that decides which rows a clip draws and
//! sounds, and [`played_inside`] is the inside with that already marked on
//! its rows. Code that goes into a compound clip uses one of the two.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use serde::de::{DeserializeOwned, Error};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{Map, Value};

use crate::draft::Draft;
use crate::enums::{TrackAttribute, TrackType};
use crate::id::TrackId;
use crate::keyframe::VOLUME_KEY;
use crate::materials::{MaterialDraft, MaterialRef};
use crate::segment::Segment;
use crate::time::TimeRange;
use crate::track::Track;

/// `cutlass_multicam` on a compound clip's material.
///
/// A value of the wrong kind under a key named here is not an error: the
/// field takes its default and the value stays in `rest`, so it is saved
/// back until the field is set.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Multicam {
    pub angles: Vec<Angle>,
    /// The id of the angle heard all through. `None`, or an id no angle
    /// has, is the first angle with sound.
    pub sound: Option<String>,
    /// Each clip plays the sound of the angle it shows, instead of one
    /// angle's all through.
    pub follow: bool,
    /// Keys this model does not name.
    pub rest: Map<String, Value>,
}

/// One angle of a multi-camera clip.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Angle {
    pub id: String,
    pub name: String,
    /// The inside row that holds the angle's clips.
    pub track: TrackId,
    /// How its place was found: [`Angle::BY_SOUND`] and the others. A word
    /// this build does not know is kept.
    pub sync: String,
    /// How sure that place is, 0 to 1. `None` was not measured.
    pub confidence: Option<f64>,
    /// How much faster its clock ran than the reference's, in parts per
    /// million. `None` was not measured.
    pub drift_ppm: Option<f64>,
    /// Keys this model does not name.
    pub rest: Map<String, Value>,
}

impl Angle {
    /// Placed by matching its sound.
    pub const BY_SOUND: &'static str = "sound";
    /// Placed by its file's timecode.
    pub const BY_TIMECODE: &'static str = "timecode";
    /// Placed by when its file was made: a guess.
    pub const BY_CREATED: &'static str = "created";
    /// Nothing placed it, so it starts where the others do.
    pub const AT_START: &'static str = "start";
    /// Placed by hand.
    pub const BY_HAND: &'static str = "hand";
}

/// The value under `key`, taken out of `map`. One that does not read as a
/// `T` is left there and the default returned.
fn take<T: Default + DeserializeOwned>(map: &mut Map<String, Value>, key: &str) -> T {
    match map.get(key).map(T::deserialize) {
        Some(Ok(value)) => {
            map.remove(key);
            value
        }
        Some(Err(_)) | None => T::default(),
    }
}

/// Put `value` under `key` when `set`, over what `rest` kept there.
fn put<T: Serialize, E: serde::ser::Error>(
    map: &mut Map<String, Value>,
    key: &str,
    value: &T,
    set: bool,
) -> Result<(), E> {
    if set {
        let value = serde_json::to_value(value).map_err(E::custom)?;
        map.insert(key.to_owned(), value);
    }
    Ok(())
}

impl<'de> Deserialize<'de> for Multicam {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut rest = Map::deserialize(deserializer)?;
        Ok(Self {
            angles: take(&mut rest, "angles"),
            sound: take(&mut rest, "sound"),
            follow: take(&mut rest, "follow"),
            rest,
        })
    }
}

impl Serialize for Multicam {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = self.rest.clone();
        put::<_, S::Error>(&mut map, "angles", &self.angles, !self.angles.is_empty())?;
        put::<_, S::Error>(&mut map, "sound", &self.sound, self.sound.is_some())?;
        put::<_, S::Error>(&mut map, "follow", &self.follow, self.follow)?;
        map.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Angle {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut rest = Map::deserialize(deserializer)?;
        Ok(Self {
            id: take(&mut rest, "id"),
            name: take(&mut rest, "name"),
            track: take(&mut rest, "track"),
            sync: take(&mut rest, "sync"),
            confidence: take(&mut rest, "confidence"),
            drift_ppm: take(&mut rest, "drift_ppm"),
            rest,
        })
    }
}

impl Serialize for Angle {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = self.rest.clone();
        let finite = |value: Option<f64>| value.is_some_and(f64::is_finite);
        put::<_, S::Error>(&mut map, "id", &self.id, !self.id.is_empty())?;
        put::<_, S::Error>(&mut map, "name", &self.name, !self.name.is_empty())?;
        let track = !self.track.as_str().is_empty();
        put::<_, S::Error>(&mut map, "track", &self.track, track)?;
        put::<_, S::Error>(&mut map, "sync", &self.sync, !self.sync.is_empty())?;
        let confidence = finite(self.confidence);
        put::<_, S::Error>(&mut map, "confidence", &self.confidence, confidence)?;
        let drift = finite(self.drift_ppm);
        put::<_, S::Error>(&mut map, "drift_ppm", &self.drift_ppm, drift)?;
        map.serialize(serializer)
    }
}

/// A field that reads as nothing when its value is of the wrong kind, so a
/// bad one does not stop the project opening.
pub(crate) fn readable<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: Deserializer<'de>,
    T: DeserializeOwned,
{
    let value = Value::deserialize(deserializer).map_err(D::Error::custom)?;
    Ok(T::deserialize(value).ok())
}

/// How sure it is that a row has sound.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Sound {
    None,
    /// It has a movie nobody has read, so it may have sound.
    Perhaps,
    Known,
}

fn sound_on(inside: &Draft, row: &Track) -> Sound {
    row.segments
        .iter()
        .filter(|clip| clip.visible)
        .map(
            |clip| match inside.materials.get(clip.material_id.as_str()) {
                Some(MaterialRef::Audio(_)) => Sound::Known,
                Some(MaterialRef::Video(video)) if video.has_sound_separated || video.no_sound => {
                    Sound::None
                }
                Some(MaterialRef::Video(video)) if video.has_audio => Sound::Known,
                Some(MaterialRef::Video(video)) if video.kind == "video" => Sound::Perhaps,
                Some(MaterialRef::Draft(_)) => Sound::Perhaps,
                _ => Sound::None,
            },
        )
        .max()
        .unwrap_or(Sound::None)
}

/// Whether `clip` plays at no volume all through. Volume keys play in place
/// of the stored volume.
fn at_no_volume(clip: &Segment) -> bool {
    let mut keys = clip
        .common_keyframes
        .iter()
        .filter(|group| matches!(group.property_type.as_str(), VOLUME_KEY | "volume"))
        .flat_map(|group| &group.keyframe_list)
        .filter_map(|key| key.values.first())
        .peekable();
    if keys.peek().is_some() {
        keys.all(|volume| *volume <= 0.0)
    } else {
        clip.volume <= 0.0
    }
}

/// Whether `row` has sound, and every clip of it is turned down to nothing.
fn turned_down(inside: &Draft, row: &Track) -> bool {
    sound_on(inside, row) != Sound::None
        && row
            .segments
            .iter()
            .filter(|clip| clip.visible)
            .all(at_no_volume)
}

/// Whether `row` is one an angle's pictures sit on, with some on it.
fn pictured(row: &Track) -> bool {
    matches!(row.kind, TrackType::Video | TrackType::Mixed) && !row.segments.is_empty()
}

/// An angle whose row is there, and what is on it. See
/// [`Multicam::rows_played`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AngleRow<'a> {
    pub angle: &'a Angle,
    pub row: &'a Track,
    /// It has a picture to show.
    pub picture: bool,
    /// It has sound, or a movie not known to have none.
    pub sound: bool,
    /// It has sound, and all of it is at volume 0, as muting the videos of a
    /// sync leaves it.
    pub turned_down: bool,
}

impl Multicam {
    /// Every angle whose row `inside` has, in order, with what is on it.
    #[must_use]
    pub fn rows_played<'a>(&'a self, inside: &'a Draft) -> Vec<AngleRow<'a>> {
        self.rows(inside)
            .map(|(angle, row)| AngleRow {
                angle,
                row,
                picture: pictured(row),
                sound: sound_on(inside, row) != Sound::None,
                turned_down: turned_down(inside, row),
            })
            .collect()
    }

    /// The angle `id` names.
    #[must_use]
    pub fn angle(&self, id: &str) -> Option<&Angle> {
        self.angles
            .iter()
            .find(|angle| !angle.id.is_empty() && angle.id == id)
    }

    /// The angles whose row `inside` has, in order, each with that row.
    fn rows<'a>(&'a self, inside: &'a Draft) -> impl Iterator<Item = (&'a Angle, &'a Track)> {
        // Looked up, not searched: a hostile file can name any number.
        let mut rows: HashMap<&str, &Track> = HashMap::with_capacity(inside.tracks.len());
        for row in &inside.tracks {
            rows.entry(row.id.as_str()).or_insert(row);
        }
        self.angles
            .iter()
            .filter_map(move |angle| Some((angle, *rows.get(angle.track.as_str())?)))
    }

    /// The row of `inside` that holds the angle `id`.
    fn row<'a>(&self, inside: &'a Draft, id: &str) -> Option<&'a Track> {
        let angle = self.angle(id)?;
        inside.tracks.iter().find(|row| row.id == angle.track)
    }

    /// Whether the angle `id` has a picture to show. A sound recorder's has
    /// none.
    #[must_use]
    pub fn has_picture(&self, inside: &Draft, id: &str) -> bool {
        self.row(inside, id).is_some_and(pictured)
    }

    /// Whether the angle `id` has sound, or a movie not known to have none.
    #[must_use]
    pub fn has_sound(&self, inside: &Draft, id: &str) -> bool {
        self.row(inside, id)
            .is_some_and(|row| sound_on(inside, row) != Sound::None)
    }

    /// Whether the angle `id` is known to have sound: a movie not said to
    /// have any is not.
    #[must_use]
    pub fn surely_sounds(&self, inside: &Draft, id: &str) -> bool {
        self.row(inside, id)
            .is_some_and(|row| sound_on(inside, row) == Sound::Known)
    }

    /// Whether the angle `id` has sound that is all at volume 0, so hearing
    /// it is hearing nothing.
    #[must_use]
    pub fn turned_down(&self, inside: &Draft, id: &str) -> bool {
        self.row(inside, id)
            .is_some_and(|row| turned_down(inside, row))
    }

    /// The stretches of `within`, a time inside the clip, that the angle `id`
    /// plays nothing in: its recording had not begun, was stopped or was
    /// over. All of it when the angle has no row.
    #[must_use]
    pub fn gaps(&self, inside: &Draft, id: &str, within: &TimeRange) -> Vec<TimeRange> {
        let mut plays: Vec<(i64, i64)> = self
            .row(inside, id)
            .into_iter()
            .flat_map(|row| &row.segments)
            .filter(|clip| clip.visible)
            .map(|clip| (clip.target.start.0, clip.target.end().0))
            .collect();
        plays.sort_unstable();
        let to = within.end().0;
        let mut at = within.start.0;
        let mut gaps = Vec::new();
        for (start, end) in plays {
            let next = start.min(to);
            if next > at {
                gaps.push(TimeRange::new(at, next - at));
            }
            at = at.max(end);
        }
        if to > at {
            gaps.push(TimeRange::new(at, to - at));
        }
        gaps
    }

    /// The angle a clip that names `angle` shows: that one, or the first
    /// with a picture when it names none, one that is gone, or one that is
    /// only sound. `None` when no angle has a picture.
    #[must_use]
    pub fn shown<'a>(&'a self, inside: &'a Draft, angle: Option<&str>) -> Option<&'a Angle> {
        let named = angle.and_then(|id| self.angle(id)).filter(|angle| {
            inside
                .tracks
                .iter()
                .any(|row| row.id == angle.track && pictured(row))
        });
        named.or_else(|| {
            self.rows(inside)
                .find(|(_, row)| pictured(row))
                .map(|(angle, _)| angle)
        })
    }

    /// The angle heard all through when the sound does not follow the
    /// picture: the one `sound` names, or the first with sound when it
    /// names none or one that is gone. `None` when no angle has sound.
    #[must_use]
    pub fn kept_sound<'a>(&'a self, inside: &'a Draft) -> Option<&'a Angle> {
        let named = self
            .sound
            .as_deref()
            .and_then(|id| self.angle(id))
            .filter(|angle| inside.tracks.iter().any(|row| row.id == angle.track));
        named.or_else(|| {
            let mut best: Option<(&Angle, Sound)> = None;
            for (angle, row) in self.rows(inside) {
                let sound = sound_on(inside, row);
                if sound > best.map_or(Sound::None, |(_, sound)| sound) {
                    best = Some((angle, sound));
                }
                if sound == Sound::Known {
                    break;
                }
            }
            best.map(|(angle, _)| angle)
        })
    }

    /// The angle a clip that names `angle` sounds.
    #[must_use]
    pub fn heard<'a>(&'a self, inside: &'a Draft, angle: Option<&str>) -> Option<&'a Angle> {
        if self.follow
            && let Some(shown) = self.shown(inside, angle)
        {
            return Some(shown);
        }
        self.kept_sound(inside)
    }

    /// Mute every angle's row of `inside` but the one kept, for builds that
    /// do not know angles: they show one row for every clip, and would
    /// otherwise play every camera's sound at once. This build decides from
    /// `sound` and `follow` and does not read that mark on an angle's row.
    /// Call it whenever the angles or the sound choice are stored.
    pub fn mute_unheard(&self, inside: &mut Draft) {
        let kept = self.kept_sound(inside).map(|angle| angle.track.clone());
        let named: HashSet<&str> = self
            .angles
            .iter()
            .map(|angle| angle.track.as_str())
            .collect();
        for row in &mut inside.tracks {
            if named.contains(row.id.as_str()) {
                row.attribute = row
                    .attribute
                    .with(TrackAttribute::MUTE, kept.as_ref() != Some(&row.id));
            }
        }
    }
}

/// Which rows of a draft are drawn and heard: as each row's own marks say,
/// and inside a multi-camera clip only the rows of the angle shown and the
/// angle heard, whatever marks those carry.
///
/// Drawn and heard are apart: the camera heard is often not the one shown.
#[derive(Clone, Debug, Default)]
pub struct PlayedRows<'a> {
    /// The rows angles name. Empty outside a multi-camera clip.
    angles: HashSet<&'a str>,
    shown: Option<&'a str>,
    heard: Option<&'a str>,
}

impl<'a> PlayedRows<'a> {
    /// The rows of a draft that is not a multi-camera clip's inside.
    #[must_use]
    pub fn plain() -> Self {
        Self::default()
    }

    /// The rows `segment` plays of the draft in its compound `material`.
    #[must_use]
    pub fn of(material: &'a MaterialDraft, segment: &Segment) -> Self {
        let (Some(multicam), Some(inside)) = (&material.multicam, material.draft.as_deref()) else {
            return Self::plain();
        };
        let angle = segment.angle.as_deref();
        let row = |angle: &'a Angle| angle.track.as_str();
        Self {
            angles: multicam.angles.iter().map(row).collect(),
            shown: multicam.shown(inside, angle).map(row),
            heard: multicam.heard(inside, angle).map(row),
        }
    }

    /// Whether `row` belongs to an angle.
    #[must_use]
    pub fn is_angle(&self, row: &Track) -> bool {
        self.angles.contains(row.id.as_str())
    }

    /// Whether `row`'s pictures are drawn.
    #[must_use]
    pub fn drawn(&self, row: &Track) -> bool {
        !self.marks(row).contains(TrackAttribute::HIDE)
    }

    /// Whether `row`'s sounds are mixed.
    #[must_use]
    pub fn heard(&self, row: &Track) -> bool {
        !self.marks(row).is_muted()
    }

    /// `row`'s marks as played.
    fn marks(&self, row: &Track) -> TrackAttribute {
        if !self.is_angle(row) {
            return row.attribute;
        }
        let id = Some(row.id.as_str());
        row.attribute
            .with(TrackAttribute::HIDE, id != self.shown)
            .with(TrackAttribute::MUTE, id != self.heard)
            .with(TrackAttribute::MUTE_BY_SOLO, false)
    }
}

/// The draft the compound clip `segment` of `draft` plays, or `None` when it
/// is not a compound clip or has no draft inside.
///
/// A plain compound's inside is returned as it is stored. A multi-camera
/// clip's comes with the angles this clip does not show hidden and those it
/// does not sound muted.
#[must_use]
pub fn played_inside<'a>(draft: &'a Draft, segment: &Segment) -> Option<Cow<'a, Draft>> {
    let Some(MaterialRef::Draft(material)) = draft.materials.get(segment.material_id.as_str())
    else {
        return None;
    };
    material.played(segment)
}

impl MaterialDraft {
    /// [`played_inside`] for a clip already known to play this material.
    #[must_use]
    pub fn played(&self, segment: &Segment) -> Option<Cow<'_, Draft>> {
        let inside = self.draft.as_deref()?;
        if self.multicam.is_none() {
            return Some(Cow::Borrowed(inside));
        }
        let rows = PlayedRows::of(self, segment);
        if inside
            .tracks
            .iter()
            .all(|row| rows.marks(row) == row.attribute)
        {
            return Some(Cow::Borrowed(inside));
        }
        let mut played = inside.clone();
        for row in &mut played.tracks {
            row.attribute = rows.marks(row);
        }
        Some(Cow::Owned(played))
    }
}

#[cfg(test)]
mod tests;
