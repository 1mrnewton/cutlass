//! A track matte: another clip of the same draft whose picture decides
//! where a clip shows. The app's own; the reference editor does not read
//! it.
//!
//! The clip shows only where the matte's picture is, by its coverage
//! ([`MatteMode::Alpha`]) or its brightness ([`MatteMode::Luma`]), and
//! `invert` keeps what it would cut. A clip that any clip of its draft
//! names as its matte is not drawn on its own. A matte that names the clip
//! itself, or no clip of its draft, is ignored.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::draft::Draft;
use crate::id::SegmentId;

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_false(value: &bool) -> bool {
    !*value
}

/// What of the matte's picture keeps the clip.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatteMode {
    /// Its coverage: the clip shows where the matte is drawn.
    #[default]
    Alpha,
    /// Its brightness, Rec. 709 weights over the premultiplied colour, so
    /// a clear pixel counts as black.
    Luma,
}

/// `cutlass_matte` on a segment.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Matte {
    /// The clip whose picture is the matte, in the same draft.
    pub source: SegmentId,
    #[serde(default)]
    pub mode: MatteMode,
    /// Keep what the matte would cut, and cut what it keeps.
    #[serde(default, skip_serializing_if = "is_false")]
    pub invert: bool,
    /// Keys this model does not name.
    #[serde(flatten, default)]
    pub rest: Map<String, Value>,
}

impl Matte {
    #[must_use]
    pub fn new(source: impl Into<SegmentId>, mode: MatteMode, invert: bool) -> Self {
        Self {
            source: source.into(),
            mode,
            invert,
            rest: Map::new(),
        }
    }
}

/// Where the clip at `track`, `segment` takes its matte from: the source's
/// track and place, with the matte. `None` when it has no matte, or the
/// matte names the clip itself or no clip of `draft`.
#[must_use]
pub fn matte_of(draft: &Draft, track: usize, segment: usize) -> Option<(usize, usize, &Matte)> {
    let clip = draft.tracks.get(track)?.segments.get(segment)?;
    let matte = clip.matte.as_ref()?;
    if matte.source == clip.id {
        return None;
    }
    let (source_track, source_segment) = find(draft, &matte.source)?;
    Some((source_track, source_segment, matte))
}

/// Whether the clip at `track`, `segment` is a matte some clip of `draft`
/// takes, so it is not drawn on its own.
#[must_use]
pub fn is_matte_source(draft: &Draft, track: usize, segment: usize) -> bool {
    let Some(id) = draft
        .tracks
        .get(track)
        .and_then(|row| row.segments.get(segment))
        .map(|clip| &clip.id)
    else {
        return false;
    };
    draft
        .tracks
        .iter()
        .flat_map(|row| &row.segments)
        .any(|clip| {
            clip.matte
                .as_ref()
                .is_some_and(|matte| &matte.source == id && &clip.id != id)
        })
}

/// The ids of every clip some other clip of `draft` names as its matte:
/// the clips not drawn on their own.
#[must_use]
pub fn matte_sources(draft: &Draft) -> std::collections::HashSet<&SegmentId> {
    draft
        .tracks
        .iter()
        .flat_map(|row| &row.segments)
        .filter_map(|clip| {
            clip.matte
                .as_ref()
                .filter(|matte| matte.source != clip.id)
                .map(|matte| &matte.source)
        })
        .collect()
}

/// Take the matte off every clip of `draft` that names `source`.
pub fn drop_mattes_from(draft: &mut Draft, source: &SegmentId) {
    for clip in draft.tracks.iter_mut().flat_map(|row| &mut row.segments) {
        if clip
            .matte
            .as_ref()
            .is_some_and(|matte| &matte.source == source)
        {
            clip.matte = None;
        }
    }
}

fn find(draft: &Draft, id: &SegmentId) -> Option<(usize, usize)> {
    draft.tracks.iter().enumerate().find_map(|(track, row)| {
        row.segments
            .iter()
            .position(|clip| &clip.id == id)
            .map(|segment| (track, segment))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Segment, TimeRange, Track};

    fn draft() -> Draft {
        let mut draft = Draft::empty("d");
        draft.tracks[0]
            .segments
            .push(Segment::new("card", "m", TimeRange::new(0, 10)));
        let mut shapes = Track::main("shapes");
        shapes
            .segments
            .push(Segment::new("screen", "s", TimeRange::new(0, 10)));
        draft.tracks.push(shapes);
        draft
    }

    #[test]
    fn a_matte_is_written_only_when_set_and_keeps_unknown_keys() {
        let mut segment = Segment::new("s", "m", TimeRange::new(0, 1));
        let bare = serde_json::to_value(&segment).unwrap();
        assert!(bare.get("cutlass_matte").is_none());
        segment.matte = Some(Matte::new("screen", MatteMode::Luma, true));
        let mut stored = serde_json::to_value(&segment).unwrap();
        assert_eq!(stored["cutlass_matte"]["source"], "screen");
        assert_eq!(stored["cutlass_matte"]["mode"], "luma");
        assert_eq!(stored["cutlass_matte"]["invert"], true);
        stored["cutlass_matte"]["future"] = Value::from(7);
        let read: Segment = serde_json::from_value(stored).unwrap();
        let matte = read.matte.as_ref().unwrap();
        assert_eq!(matte.mode, MatteMode::Luma);
        assert!(matte.invert);
        assert!(read.rest.get("cutlass_matte").is_none());
        let again = serde_json::to_value(&read).unwrap();
        assert_eq!(again["cutlass_matte"]["future"], 7);
    }

    #[test]
    fn a_bare_matte_reads_as_alpha_not_inverted() {
        let matte: Matte = serde_json::from_str(r#"{"source":"x"}"#).unwrap();
        assert_eq!(matte.mode, MatteMode::Alpha);
        assert!(!matte.invert);
        let written = serde_json::to_value(&matte).unwrap();
        assert!(written.get("invert").is_none());
    }

    #[test]
    fn a_matte_resolves_in_its_draft_and_marks_its_source() {
        let mut draft = draft();
        assert!(matte_of(&draft, 0, 0).is_none());
        draft.tracks[0].segments[0].matte = Some(Matte::new("screen", MatteMode::Alpha, false));
        let (track, segment, matte) = matte_of(&draft, 0, 0).unwrap();
        assert_eq!((track, segment), (1, 0));
        assert_eq!(matte.source, SegmentId::new("screen"));
        assert!(is_matte_source(&draft, 1, 0));
        assert!(!is_matte_source(&draft, 0, 0));
        let sources = matte_sources(&draft);
        assert_eq!(sources.len(), 1);
        assert!(sources.contains(&SegmentId::new("screen")));
    }

    #[test]
    fn a_matte_on_itself_or_on_nothing_is_ignored() {
        let mut draft = draft();
        draft.tracks[0].segments[0].matte = Some(Matte::new("card", MatteMode::Alpha, false));
        assert!(matte_of(&draft, 0, 0).is_none());
        assert!(!is_matte_source(&draft, 0, 0));
        assert!(matte_sources(&draft).is_empty());
        draft.tracks[0].segments[0].matte = Some(Matte::new("gone", MatteMode::Alpha, false));
        assert!(matte_of(&draft, 0, 0).is_none());
    }

    #[test]
    fn dropping_a_source_takes_its_mattes_off() {
        let mut draft = draft();
        draft.tracks[0].segments[0].matte = Some(Matte::new("screen", MatteMode::Alpha, false));
        drop_mattes_from(&mut draft, &SegmentId::new("other"));
        assert!(draft.tracks[0].segments[0].matte.is_some());
        drop_mattes_from(&mut draft, &SegmentId::new("screen"));
        assert!(draft.tracks[0].segments[0].matte.is_none());
    }
}
