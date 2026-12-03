//! Link on a selected clip, as every screen offers it: a clip off the main
//! row links to the main clip under its start, so it moves with it; a main
//! clip links the free clips that start over it. On a linked clip the same
//! button unlinks it, as one undo step.

use std::collections::BTreeSet;

use cutlass_model::{Draft, SegmentId, Track, TrackAttribute};
use cutlass_session::Request;

fn linked_ids(draft: &Draft) -> BTreeSet<&SegmentId> {
    draft
        .relationships
        .iter()
        .filter(|relationship| relationship.kind == "linkage")
        .flat_map(|relationship| &relationship.id_to_id)
        .flat_map(|pair| [&pair.owner, &pair.dependent])
        .collect()
}

fn locked(track: &Track) -> bool {
    track.attribute.contains(TrackAttribute::LOCK)
}

/// What Link does to clip `segment_id`: unlink it when it is linked, else
/// link it. `None` when there is nothing to link it to.
#[must_use]
pub fn link_requests(draft: &Draft, segment_id: &SegmentId) -> Option<Vec<Request>> {
    let linked = linked_ids(draft);
    if linked.contains(segment_id) {
        return Some(vec![Request::Unlink {
            segment_id: segment_id.clone(),
        }]);
    }
    let (track, segment) = draft.tracks.iter().find_map(|track| {
        track
            .segments
            .iter()
            .find(|segment| &segment.id == segment_id)
            .map(|segment| (track, segment))
    })?;
    if locked(track) {
        return None;
    }
    let main = draft.main_track()?;
    if locked(main) {
        return None;
    }
    let requests: Vec<Request> = if track.is_main() {
        let span = &segment.target;
        draft
            .tracks
            .iter()
            .filter(|other| !other.is_main() && !locked(other))
            .flat_map(|other| &other.segments)
            .filter(|other| {
                !linked.contains(&other.id)
                    && span.start.0 <= other.target.start.0
                    && other.target.start.0 < span.end().0
            })
            .map(|other| Request::Link {
                owner: segment_id.clone(),
                dependent: other.id.clone(),
            })
            .collect()
    } else {
        let start = segment.target.start.0;
        let owner = main
            .segments
            .iter()
            .find(|main| main.target.start.0 <= start && start < main.target.end().0)?;
        vec![Request::Link {
            owner: owner.id.clone(),
            dependent: segment_id.clone(),
        }]
    };
    (!requests.is_empty()).then_some(requests)
}

/// Whether clip `segment_id` is linked to another clip.
#[must_use]
pub fn clip_linked(draft: &Draft, segment_id: &SegmentId) -> bool {
    linked_ids(draft).contains(segment_id)
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, Segment, SegmentId, TimeRange, Track, TrackFlag};
    use cutlass_session::Session;

    use crate::{clip_linked, link_requests};

    fn segment(id: &str, start: i64, duration: i64) -> Segment {
        Segment::new(id, "media", TimeRange::new(start, duration))
    }

    #[test]
    fn an_overlay_links_to_the_main_clip_under_it_and_unlinks_again() {
        let mut draft = Draft::empty("D");
        let mut main = Track::main("main");
        main.segments = vec![
            segment("a", 0, 1_000_000),
            segment("b", 1_000_000, 1_000_000),
        ];
        let mut over = Track::main("over");
        over.flag = TrackFlag::SubVideo;
        over.segments = vec![
            segment("x", 1_200_000, 300_000),
            segment("y", 1_500_000, 300_000),
        ];
        draft.tracks = vec![main, over];
        let mut session = Session::open(draft);
        let x = SegmentId::new("x");
        assert!(!clip_linked(session.draft(), &x));

        let link = link_requests(session.draft(), &x).unwrap();
        session.apply(session.revision(), &link).unwrap();
        assert!(clip_linked(session.draft(), &x));
        assert!(clip_linked(session.draft(), &SegmentId::new("b")));

        // The main clip links the free clip still over it.
        let b = SegmentId::new("b");
        let unlink = link_requests(session.draft(), &b).unwrap();
        session.apply(session.revision(), &unlink).unwrap();
        assert!(!clip_linked(session.draft(), &x));
        let both = link_requests(session.draft(), &b).unwrap();
        assert_eq!(both.len(), 2);
        session.apply(session.revision(), &both).unwrap();
        assert!(clip_linked(session.draft(), &SegmentId::new("y")));

        // Nothing over the first main clip: nothing to link.
        assert!(link_requests(session.draft(), &SegmentId::new("a")).is_none());
        assert!(link_requests(session.draft(), &SegmentId::new("gone")).is_none());
    }
}
