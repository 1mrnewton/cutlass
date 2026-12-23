//! Where a library item goes when it is added at the end of its lane.
//!
//! A picture goes after the last clip on the main lane. Anything else, or a
//! picture while main is locked, goes after the last clip on the first
//! unlocked lane of its kind. With no such lane, a new lane of that kind
//! opens and the clip starts at zero.

use cutlass_model::{Draft, MetaType, Micros, Track, TrackAttribute, TrackId, TrackType};

use crate::effect_shelf::carries_clip_effects;
use crate::lane::lane_category;

/// The lane an appended clip lands on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AppendLane {
    /// An existing track.
    Track(TrackId),
    /// A track of this kind that the request must insert first.
    New(TrackType),
}

/// Where an appended clip lands and when it starts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Append {
    pub lane: AppendLane,
    pub start: Micros,
}

/// The first unlocked `kind` row with nothing between `at` and `at +
/// length`, or `None` when a new row must open. A clip added at the
/// playhead, such as a title or an effect, goes here. An effect row the
/// timeline draws no row for, as it carries only effects riding on clips,
/// is passed over, and so is a row that is turned off, where the new clip
/// would not be seen or heard.
#[must_use]
pub fn free_row(draft: &Draft, kind: TrackType, at: Micros, length: Micros) -> Option<TrackId> {
    let at = at.0.max(0);
    let end = at.saturating_add(length.0);
    draft
        .tracks
        .iter()
        .find(|track| {
            track.kind == kind
                && !track.attribute.contains(TrackAttribute::LOCK)
                && !turned_off(track)
                && !carries_clip_effects(draft, track)
                && track.segments.iter().all(|segment| {
                    let start = segment.target.start.0;
                    let stop = start.saturating_add(segment.target.duration.0);
                    stop <= at || start >= end
                })
        })
        .map(|track| track.id.clone())
}

/// Whether what `track` holds is left out of the movie: a sound row that is
/// muted, or any other row that is hidden.
fn turned_off(track: &Track) -> bool {
    track.attribute.contains(if track.kind == TrackType::Audio {
        TrackAttribute::MUTE
    } else {
        TrackAttribute::HIDE
    })
}

/// The lane kind and length of a library item, or `None` when the draft
/// has no video or audio material with that id.
///
/// A video material lands by its meta type and falls back to video. An
/// audio material lands on audio.
#[must_use]
pub fn material_span(draft: &Draft, id: &str) -> Option<(TrackType, Micros)> {
    if let Some(video) = draft
        .materials
        .videos
        .iter()
        .find(|item| item.id.as_str() == id)
    {
        let kind = MetaType::parse(&video.kind)
            .and_then(lane_category)
            .unwrap_or(TrackType::Video);
        return Some((kind, video.duration));
    }
    let audio = draft
        .materials
        .audios
        .iter()
        .find(|item| item.id.as_str() == id)?;
    Some((TrackType::Audio, audio.duration))
}

/// The end of the lane a clip of `kind` is added to.
#[must_use]
pub fn append_placement(draft: &Draft, kind: TrackType) -> Append {
    let open = |track: &&Track| !track.attribute.contains(TrackAttribute::LOCK);
    let main = if kind == TrackType::Video {
        draft.main_track().filter(open)
    } else {
        None
    };
    let target = main.or_else(|| {
        draft
            .tracks
            .iter()
            .filter(open)
            .find(|track| track.kind == kind && !carries_clip_effects(draft, track))
    });
    match target {
        Some(track) => Append {
            lane: AppendLane::Track(track.id.clone()),
            start: Micros(
                track
                    .segments
                    .iter()
                    .map(|segment| segment.target.end().0)
                    .max()
                    .unwrap_or(0),
            ),
        },
        None => Append {
            lane: AppendLane::New(kind),
            start: Micros(0),
        },
    }
}

#[cfg(test)]
mod tests {
    use cutlass_model::{
        Draft, MaterialAudio, MaterialId, MaterialVideo, Micros, Segment, TimeRange, Track,
        TrackAttribute, TrackId, TrackType,
    };

    use super::{Append, AppendLane, append_placement, free_row, material_span};

    fn draft() -> Draft {
        let mut draft = Draft::empty("draft");
        let mut photo = MaterialVideo::new("photo");
        photo.kind = "photo".to_owned();
        photo.duration = Micros(3_000_000);
        draft.materials.videos.push(photo);
        draft.materials.audios.push(MaterialAudio {
            id: MaterialId::new("song"),
            duration: Micros(2_000_000),
            ..MaterialAudio::default()
        });
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "photo", TimeRange::new(0, 1_000_000)));
        draft.tracks[0].segments.push(Segment::new(
            "b",
            "photo",
            TimeRange::new(1_500_000, 500_000),
        ));
        draft
    }

    #[test]
    fn a_picture_goes_after_the_last_main_clip() {
        let draft = draft();
        assert_eq!(
            material_span(&draft, "photo"),
            Some((TrackType::Video, Micros(3_000_000)))
        );
        assert_eq!(
            append_placement(&draft, TrackType::Video),
            Append {
                lane: AppendLane::Track(draft.tracks[0].id.clone()),
                start: Micros(2_000_000),
            }
        );
    }

    #[test]
    fn a_sound_opens_an_audio_lane_then_follows_its_last_clip() {
        let mut draft = draft();
        assert_eq!(
            material_span(&draft, "song"),
            Some((TrackType::Audio, Micros(2_000_000)))
        );
        assert_eq!(
            append_placement(&draft, TrackType::Audio),
            Append {
                lane: AppendLane::New(TrackType::Audio),
                start: Micros(0),
            }
        );
        let mut sound = Track::main("sound");
        sound.kind = TrackType::Audio;
        sound.segments.push(Segment::new(
            "s",
            "song",
            TimeRange::new(250_000, 2_000_000),
        ));
        draft.tracks.push(sound);
        assert_eq!(
            append_placement(&draft, TrackType::Audio),
            Append {
                lane: AppendLane::Track(TrackId::new("sound")),
                start: Micros(2_250_000),
            }
        );
    }

    #[test]
    fn a_locked_main_lane_sends_a_picture_to_a_new_lane() {
        let mut draft = draft();
        draft.tracks[0].attribute = TrackAttribute(TrackAttribute::LOCK);
        assert_eq!(
            append_placement(&draft, TrackType::Video).lane,
            AppendLane::New(TrackType::Video)
        );
    }

    #[test]
    fn a_free_row_is_never_one_turned_off() {
        let with = |kind: TrackType, first: i32| {
            let mut draft = Draft::empty("draft");
            for (id, attribute) in [("first", first), ("second", 0)] {
                let mut row = Track::main(id);
                row.kind = kind.clone();
                row.attribute = TrackAttribute(attribute);
                draft.tracks.push(row);
            }
            let row = free_row(&draft, kind, Micros(0), Micros(1_000_000));
            row.map(|row| row.as_str().to_owned())
        };
        let (hide, mute) = (TrackAttribute::HIDE, TrackAttribute::MUTE);
        for kind in [
            TrackType::Text,
            TrackType::Sticker,
            TrackType::Effect,
            TrackType::Filter,
            TrackType::Adjust,
        ] {
            assert_eq!(with(kind.clone(), 0).as_deref(), Some("first"), "{kind:?}");
            assert_eq!(with(kind.clone(), hide).as_deref(), Some("second"));
            assert_eq!(with(kind, mute).as_deref(), Some("first"));
        }
        assert_eq!(with(TrackType::Audio, mute).as_deref(), Some("second"));
        assert_eq!(with(TrackType::Audio, hide).as_deref(), Some("first"));

        // With every row off a new one must open.
        let mut draft = Draft::empty("draft");
        let mut row = Track::main("text");
        row.kind = TrackType::Text;
        row.attribute = TrackAttribute(hide);
        draft.tracks.push(row);
        assert_eq!(
            free_row(&draft, TrackType::Text, Micros(0), Micros(1_000_000)),
            None
        );
    }

    #[test]
    fn an_unknown_material_has_no_span() {
        assert_eq!(material_span(&draft(), "missing"), None);
    }
}
