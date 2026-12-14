//! Free layer: picture clips stacked by their own layer instead of by
//! their tracks.
//!
//! With Free layer off the rows give the order, bottom row first, for
//! every kind. With it on, the pictures of one kind trade places among
//! the places their kind holds by their `render_index`
//! ([`cutlass_model::PaintLayers`]), and Arrange moves a clip above or
//! below the clips of its kind it overlaps in time; effects, filters and
//! adjustments keep their rows.

use cutlass_model::{Draft, SegmentId, TrackType, is_free_picture as is_picture};

use super::locate;
use super::{EditError, ensure_unlocked};
use crate::request::Arrange;

/// How far a kind's layers reach either side of its own floor.
const BAND: i32 = 1_000;

fn floor(kind: &TrackType) -> i32 {
    kind.clone().render_floor().unwrap_or(0)
}

/// Turn Free layer on or off. Either way every picture clip goes back on
/// its track kind's layer, so the tracks give the order until a clip is
/// arranged; turning it on when it is on changes nothing.
pub fn set_free_layer(draft: &mut Draft, on: bool) {
    let was = draft.config.free_layer;
    draft.config.free_layer = on;
    // Turning it on keeps the look: every picture starts on its kind's
    // layer, where the tracks give the order, whatever an earlier save
    // left in its layer.
    if on && was {
        return;
    }
    for track in &mut draft.tracks {
        if !is_picture(&track.kind) {
            continue;
        }
        let floor = floor(&track.kind);
        for segment in &mut track.segments {
            segment.render_index = floor;
        }
    }
}

/// The picture clips of `segment_id`'s kind that overlap it in time, it
/// among them, front first: the clips Arrange moves it among, in the order
/// the frame draws them. Alone, it is the only one.
pub fn layer_stack(draft: &Draft, segment_id: &SegmentId) -> Result<Vec<SegmentId>, EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    if !is_picture(&draft.tracks[track_index].kind) {
        return Err(EditError::FreeLayer);
    }
    let (stack, _) = overlap_stack(draft, track_index, segment_index);
    Ok(stack
        .into_iter()
        .rev()
        .map(|(_, track, segment)| draft.tracks[track].segments[segment].id.clone())
        .collect())
}

/// A clip's layer, track index and segment index: the key the frame
/// draws it by.
type StackKey = (i32, usize, usize);

/// The clip at `segment_index` on `track_index` and the picture clips of
/// its kind it overlaps, bottom first by the key the frame draws them in,
/// with the clip's own key.
fn overlap_stack(
    draft: &Draft,
    track_index: usize,
    segment_index: usize,
) -> (Vec<StackKey>, StackKey) {
    let track = &draft.tracks[track_index];
    let floor = floor(&track.kind);
    let band = (floor - BAND)..=(floor + BAND - 1);
    let free = draft.config.free_layer;
    // Off, every clip is on its kind's layer and the rows decide.
    let layer = |kind: &TrackType, own: i32| if free { own } else { self::floor(kind) };
    let own = &track.segments[segment_index];
    let mine = (
        layer(&track.kind, own.render_index),
        track_index,
        segment_index,
    );
    let span = own.target.clone();
    let mut stack = vec![mine];
    for (index, other_track) in draft.tracks.iter().enumerate() {
        if !is_picture(&other_track.kind) {
            continue;
        }
        for (at, segment) in other_track.segments.iter().enumerate() {
            let overlaps =
                segment.target.start.0 < span.end().0 && span.start.0 < segment.target.end().0;
            let key = layer(&other_track.kind, segment.render_index);
            if (index, at) != (track_index, segment_index) && overlaps && band.contains(&key) {
                stack.push((key, index, at));
            }
        }
    }
    stack.sort_unstable_by_key(|&(layer, track, segment)| {
        cutlass_model::paint_order(layer, track, segment)
    });
    (stack, mine)
}

/// Move the clip one step, all the way, or to a place up or down among the
/// picture clips of its kind it overlaps in time. Needs Free layer on.
pub fn arrange(draft: &mut Draft, segment_id: &SegmentId, step: Arrange) -> Result<(), EditError> {
    if !draft.config.free_layer {
        return Err(EditError::FreeLayer);
    }
    let (track_index, segment_index) = locate(draft, segment_id)?;
    let track = &draft.tracks[track_index];
    ensure_unlocked(track.attribute)?;
    if !is_picture(&track.kind) {
        return Err(EditError::FreeLayer);
    }
    let floor = floor(&track.kind);
    let band = (floor - BAND)..=(floor + BAND - 1);
    // The stack in drawing order, bottom first; the clip moves within it
    // and the stack is numbered again from its lowest layer, so the others
    // keep their order.
    let (mut stack, mine) = overlap_stack(draft, track_index, segment_index);
    if stack.len() < 2 {
        return Ok(());
    }
    let base = stack[0].0;
    let at = stack.iter().position(|key| *key == mine).unwrap_or(0);
    let moved = stack.remove(at);
    let to = match step {
        Arrange::Forward => (at + 1).min(stack.len()),
        Arrange::Backward => at.saturating_sub(1),
        Arrange::Front => stack.len(),
        Arrange::Back => 0,
        // Counted from the front: 0 is the front, past the back is the back.
        Arrange::To(place) => stack
            .len()
            .saturating_sub(usize::try_from(place).unwrap_or(usize::MAX)),
    };
    if to == at {
        return Ok(());
    }
    stack.insert(to, moved);
    for (place, (_, track, segment)) in stack.into_iter().enumerate() {
        let layer = base.saturating_add(i32::try_from(place).unwrap_or(i32::MAX));
        draft.tracks[track].segments[segment].render_index =
            layer.clamp(*band.start(), *band.end());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, Segment, TimeRange, Track};

    use crate::edit::EditError;
    use crate::request::{Arrange, Request};
    use crate::session::Session;

    /// A main clip and two overlays over it, the second above the first.
    fn stacked() -> Session {
        let mut draft = Draft::empty("D");
        draft.tracks[0]
            .segments
            .push(Segment::new("main", "m", TimeRange::new(0, 3_000_000)));
        for id in ["low", "high"] {
            let mut track = Track::main(id);
            track.flag = cutlass_model::TrackFlag::SubVideo;
            track
                .segments
                .push(Segment::new(id, "m", TimeRange::new(0, 1_000_000)));
            // File order is the row order, top first: each new row goes on top.
            draft.tracks.insert(0, track);
        }
        Session::open(draft)
    }

    /// The segment ids in the order the frame draws them, bottom first.
    fn order(session: &Session) -> Vec<String> {
        let painted = cutlass_model::PaintLayers::of(session.draft());
        let mut keys = Vec::new();
        for (track, row) in session.draft().tracks.iter().enumerate() {
            for (at, segment) in row.segments.iter().enumerate() {
                keys.push((painted.order(track, at), segment.id.to_string()));
            }
        }
        keys.sort();
        keys.into_iter().map(|(_, id)| id).collect()
    }

    fn apply(session: &mut Session, request: Request) -> Result<u64, EditError> {
        let revision = session.revision();
        session.apply(revision, &[request])
    }

    fn arrange(id: &str, step: Arrange) -> Request {
        Request::Arrange {
            segment_id: id.into(),
            step,
        }
    }

    #[test]
    fn free_layer_lets_a_clip_move_above_and_below_the_ones_it_overlaps() {
        let mut session = stacked();
        assert_eq!(order(&session), ["main", "low", "high"]);
        assert_eq!(
            apply(&mut session, arrange("low", Arrange::Front)),
            Err(EditError::FreeLayer),
            "off, the tracks give the order"
        );
        apply(&mut session, Request::SetFreeLayer { on: true }).unwrap();
        assert!(session.draft().config.free_layer);
        apply(&mut session, arrange("low", Arrange::Front)).unwrap();
        assert_eq!(order(&session), ["main", "high", "low"]);
        apply(&mut session, arrange("main", Arrange::Front)).unwrap();
        assert_eq!(order(&session), ["high", "low", "main"]);
        apply(&mut session, arrange("main", Arrange::Backward)).unwrap();
        assert_eq!(order(&session), ["high", "main", "low"]);
        apply(&mut session, arrange("low", Arrange::Back)).unwrap();
        assert_eq!(order(&session), ["low", "high", "main"]);
        apply(&mut session, arrange("high", Arrange::Forward)).unwrap();
        assert_eq!(order(&session), ["low", "main", "high"]);
        // At the top already, Front changes nothing.
        let before = session.draft().clone();
        apply(&mut session, arrange("high", Arrange::Front)).unwrap();
        assert_eq!(session.draft().tracks, before.tracks);
        // One undo each; off puts the tracks back in charge.
        session.undo().unwrap();
        assert_eq!(order(&session), ["low", "main", "high"]);
        apply(&mut session, Request::SetFreeLayer { on: false }).unwrap();
        assert_eq!(order(&session), ["main", "low", "high"]);
        session.undo().unwrap();
        assert_eq!(order(&session), ["low", "main", "high"]);
    }

    fn stack(session: &Session, id: &str) -> Vec<String> {
        super::layer_stack(session.draft(), &id.into())
            .unwrap()
            .into_iter()
            .map(|id| id.to_string())
            .collect()
    }

    #[test]
    fn the_layer_stack_lists_the_overlapping_pictures_front_first() {
        let mut session = stacked();
        // Off, the rows decide: the top row is in front.
        assert_eq!(stack(&session, "low"), ["high", "low", "main"]);
        assert_eq!(stack(&session, "main"), stack(&session, "high"));
        apply(&mut session, Request::SetFreeLayer { on: true }).unwrap();
        assert_eq!(stack(&session, "low"), ["high", "low", "main"]);
        apply(&mut session, arrange("main", Arrange::Front)).unwrap();
        assert_eq!(stack(&session, "low"), ["main", "high", "low"]);
        // The stack is what the frame draws, front first.
        let mut drawn = order(&session);
        drawn.reverse();
        assert_eq!(stack(&session, "low"), drawn);
    }

    #[test]
    fn a_clip_alone_or_not_a_picture_has_no_one_to_pass() {
        let mut draft = Draft::empty("D");
        draft.tracks[0]
            .segments
            .push(Segment::new("main", "m", TimeRange::new(0, 1_000_000)));
        let mut late = Track::main("late");
        late.flag = cutlass_model::TrackFlag::SubVideo;
        late.segments.push(Segment::new(
            "late",
            "m",
            TimeRange::new(1_000_000, 1_000_000),
        ));
        draft.tracks.insert(0, late);
        let mut sound = Track::main("sound");
        sound.kind = cutlass_model::TrackType::Audio;
        sound
            .segments
            .push(Segment::new("sound", "m", TimeRange::new(0, 1_000_000)));
        draft.tracks.push(sound);
        let session = Session::open(draft);
        assert_eq!(
            stack(&session, "late"),
            ["late"],
            "touching is not overlapping"
        );
        assert_eq!(
            super::layer_stack(session.draft(), &"sound".into()),
            Err(EditError::FreeLayer)
        );
        assert!(super::layer_stack(session.draft(), &"gone".into()).is_err());
    }

    #[test]
    fn to_puts_a_clip_at_a_place_counted_from_the_front() {
        let mut session = stacked();
        apply(&mut session, Request::SetFreeLayer { on: true }).unwrap();
        assert_eq!(stack(&session, "low"), ["high", "low", "main"]);
        apply(&mut session, arrange("main", Arrange::To(0))).unwrap();
        assert_eq!(stack(&session, "low"), ["main", "high", "low"]);
        apply(&mut session, arrange("main", Arrange::To(1))).unwrap();
        assert_eq!(stack(&session, "low"), ["high", "main", "low"]);
        apply(&mut session, arrange("high", Arrange::To(2))).unwrap();
        assert_eq!(stack(&session, "low"), ["main", "low", "high"]);
        // Past the back is the back; at its own place it changes nothing.
        apply(&mut session, arrange("main", Arrange::To(u32::MAX))).unwrap();
        assert_eq!(stack(&session, "low"), ["low", "high", "main"]);
        let before = session.draft().clone();
        apply(&mut session, arrange("high", Arrange::To(1))).unwrap();
        assert_eq!(session.draft().tracks, before.tracks);
        // Each request is one undo step, the one that changed nothing too.
        session.undo().unwrap();
        assert_eq!(stack(&session, "low"), ["low", "high", "main"]);
        session.undo().unwrap();
        assert_eq!(stack(&session, "low"), ["main", "low", "high"]);
    }

    #[test]
    fn turning_free_layer_on_keeps_the_look_whatever_a_save_left() {
        let mut session = stacked();
        // An earlier save left layers that would put main in front.
        let mut draft = session.draft().clone();
        let main = draft.tracks.len() - 1;
        draft.tracks[main].segments[0].render_index = 500;
        session = Session::open(draft);
        assert_eq!(order(&session), ["main", "low", "high"]);
        apply(&mut session, Request::SetFreeLayer { on: true }).unwrap();
        assert_eq!(order(&session), ["main", "low", "high"]);
        // On again changes nothing an Arrange did.
        apply(&mut session, arrange("main", Arrange::Front)).unwrap();
        apply(&mut session, Request::SetFreeLayer { on: true }).unwrap();
        assert_eq!(order(&session), ["low", "high", "main"]);
    }
}
