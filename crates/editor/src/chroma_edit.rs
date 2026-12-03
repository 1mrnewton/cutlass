//! A picture's chroma key as every screen edits it: the key as it plays at
//! a moment, and the requests that set it, keying its keyed parts where the
//! playhead is, or take it off with its keys.

use cutlass_effects::Chroma;
use cutlass_model::{
    CHROMA_SHADOW_KEYS, CHROMA_STRENGTH_KEYS, Draft, MaterialId, Micros, SegmentId,
};
use cutlass_session::Request;

use crate::key_here;

fn segment<'a>(draft: &'a Draft, segment_id: &SegmentId) -> Option<&'a cutlass_model::Segment> {
    draft
        .tracks
        .iter()
        .flat_map(|track| &track.segments)
        .find(|segment| &segment.id == segment_id)
}

/// Clip `segment_id`'s chroma key as it plays at `time`, when it has one.
#[must_use]
pub fn clip_chroma(draft: &Draft, segment_id: &SegmentId, time: Micros) -> Option<Chroma> {
    cutlass_effects::segment_colour_at(draft, segment(draft, segment_id)?, time).chroma
}

/// The requests that key `color` (`#rrggbb`) out of clip `segment_id` with
/// its strength, shadow, feather and clean up, each 0 to 1, stored under
/// `material_id`. Each keyed part that changed is keyed at `time`. An empty
/// colour takes the key off, and its keys with it.
#[must_use]
pub fn chroma_requests(
    draft: &Draft,
    segment_id: &SegmentId,
    time: Micros,
    color: &str,
    [strength, shadow, feather, clean_up]: [f64; 4],
    material_id: MaterialId,
) -> Vec<Request> {
    let was = clip_chroma(draft, segment_id, time);
    let mut requests = vec![Request::SetChroma {
        segment_id: segment_id.clone(),
        material_id,
        color: color.to_owned(),
        strength,
        shadow,
        feather,
        clean_up,
    }];
    let names: [&[&str]; 2] = [&CHROMA_STRENGTH_KEYS, &CHROMA_SHADOW_KEYS];
    if color.is_empty() {
        if let Some(segment) = segment(draft, segment_id)
            && names
                .iter()
                .any(|names| cutlass_model::has_keys(segment, names))
        {
            requests.push(Request::SetKeyframes {
                segment_id: segment_id.clone(),
                keyframes: segment
                    .common_keyframes
                    .iter()
                    .filter(|group| {
                        !names
                            .iter()
                            .any(|names| names.contains(&group.property_type.as_str()))
                    })
                    .cloned()
                    .collect(),
            });
        }
    } else {
        let parts = [
            (names[0], strength, was.map(|was| was.strength)),
            (names[1], shadow, was.map(|was| was.shadow)),
        ];
        for (names, value, before) in parts {
            if before.is_none_or(|before| (f64::from(before) - value).abs() > 1e-6)
                && let Some(key) = key_here(draft, segment_id, time, names, &[value])
            {
                requests.push(key);
            }
        }
    }
    requests
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, MaterialId, Micros, Segment, SegmentId, TimeRange};
    use cutlass_session::{Request, Session};

    use crate::{chroma_requests, clip_chroma};

    fn with_picture() -> (Session, SegmentId) {
        let mut draft = Draft::empty("D");
        draft.tracks[0]
            .segments
            .push(Segment::new("a", "m", TimeRange::new(0, 2_000_000)));
        (Session::open_project(draft), SegmentId::new("a"))
    }

    #[test]
    fn a_key_goes_on_changes_and_comes_off() {
        let (mut session, clip) = with_picture();
        assert_eq!(clip_chroma(session.draft(), &clip, Micros(0)), None);
        let requests = chroma_requests(
            session.draft(),
            &clip,
            Micros(0),
            "#00ff00",
            [0.5, 0.25, 0.1, 0.2],
            MaterialId::new("mat-chroma-1"),
        );
        assert_eq!(requests.len(), 1);
        session.apply(session.revision(), &requests).unwrap();
        let chroma = clip_chroma(session.draft(), &clip, Micros(0)).unwrap();
        assert_eq!(chroma.hex(), "#00ff00");
        assert!((chroma.strength - 0.5).abs() < 1e-6);
        assert!((chroma.feather - 0.1).abs() < 1e-6);

        let off = chroma_requests(
            session.draft(),
            &clip,
            Micros(0),
            "",
            [0.0; 4],
            MaterialId::new("mat-chroma-2"),
        );
        assert!(matches!(off[0], Request::SetChroma { .. }));
        session.apply(session.revision(), &off).unwrap();
        assert_eq!(clip_chroma(session.draft(), &clip, Micros(0)), None);
    }
}
