use cutlass_model::{Draft, MaterialRef, Micros, Segment, SegmentId, TimeRange};

use crate::request::TrimEdge;

use super::speed::map_timeline_to_source;
use super::{EditError, ensure_unlocked};
use super::{ensure_clear, locate};

pub fn trim(
    draft: &mut Draft,
    segment_id: &SegmentId,
    edge: TrimEdge,
    time: Micros,
) -> Result<(), EditError> {
    let (track_index, segment_index) = locate(draft, segment_id)?;
    ensure_unlocked(draft.tracks[track_index].attribute)?;
    let current = draft.tracks[track_index].segments[segment_index].clone();
    let mut next = current.clone();
    let speed = super::speed::timeline_speed(draft, &current);
    let backward = current.plays_backward(&draft.materials);
    apply_edge(&mut next, edge, time, speed, backward)?;
    if !reaches_anywhere(draft, &mut next) {
        within_media(draft, &next, edge, backward)?;
    }
    if super::magnet::packs(draft.config.maintrack_adsorb, &draft.tracks[track_index]) {
        // The packed row sets every start, so only the length and the
        // footage change: the clip keeps its place in the order, and its
        // start may reach before the row's start or the clip before it,
        // which is how the first clip shows earlier footage.
        next.target.start = current.target.start;
    } else {
        ensure_clear(&draft.tracks[track_index], &next, segment_id)?;
    }
    draft.tracks[track_index].segments[segment_index] = next;
    Ok(())
}

/// A copy of `segment` reaching from `start` to `end` on the timeline over
/// the same footage: each frame it shares with `segment` plays at the
/// same time, and its keys stay on the moments they were set on. A still
/// shows its one picture however far it reaches, and a 3D model moves both
/// ways; other media must reach that far.
pub(super) fn reach(
    draft: &Draft,
    segment: &Segment,
    start: Micros,
    end: Micros,
) -> Result<Segment, EditError> {
    let speed = super::speed::timeline_speed(draft, segment);
    let backward = segment.plays_backward(&draft.materials);
    let mut next = segment.clone();
    // The far edge first, so the near one never passes it.
    if end.0 > next.target.start.0 {
        apply_edge(&mut next, TrimEdge::End, end, speed, backward)?;
        apply_edge(&mut next, TrimEdge::Start, start, speed, backward)?;
    } else {
        apply_edge(&mut next, TrimEdge::Start, start, speed, backward)?;
        apply_edge(&mut next, TrimEdge::End, end, speed, backward)?;
    }
    if !reaches_anywhere(draft, &mut next) {
        within_media(draft, &next, TrimEdge::Start, backward)?;
        within_media(draft, &next, TrimEdge::End, backward)?;
    }
    Ok(next)
}

/// `segment`, which starts before zero and ends after it, without the part
/// before zero. What is left plays at the times it did.
pub(super) fn from_zero(draft: &Draft, segment: &Segment) -> Result<Segment, EditError> {
    let speed = super::speed::timeline_speed(draft, segment);
    let backward = segment.plays_backward(&draft.materials);
    let mut next = segment.clone();
    apply_edge(&mut next, TrimEdge::Start, Micros(0), speed, backward)?;
    Ok(next)
}

/// Whether the clip's media has no length of its own to stay within: a
/// still or a 3D model, whose clip can be any length. A still is the same
/// picture all through, so its range is put back to start no earlier than
/// 0. A model's may start before 0, so that what the clip already showed
/// stays at its times: an animation that repeats was going round before
/// then too, and one that plays once waits in its first pose.
fn reaches_anywhere(draft: &Draft, segment: &mut Segment) -> bool {
    let Some(MaterialRef::Video(video)) = draft.materials.get(segment.material_id.as_str()) else {
        return false;
    };
    if video.is_still()
        && !video.is_model()
        && let Some(source) = segment.source_range.as_mut()
    {
        source.start = Micros(source.start.0.max(0));
    }
    video.is_endless()
}

/// Move one edge of the clip. The frames the clip keeps stay at their
/// times: forward, the start edge is the first source frame and the end
/// edge the last; a clip that plays `backward` has them the other way
/// round.
pub(super) fn apply_edge(
    segment: &mut Segment,
    edge: TrimEdge,
    time: Micros,
    speed: f64,
    backward: bool,
) -> Result<(), EditError> {
    let end = segment
        .target
        .start
        .0
        .checked_add(segment.target.duration.0)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    match edge {
        TrimEdge::Start => {
            let duration = end
                .checked_sub(time.0)
                .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
            if duration <= 0 {
                return Err(EditError::Range(
                    cutlass_model::RangeError::NonPositiveDuration,
                ));
            }
            let delta = time
                .0
                .checked_sub(segment.target.start.0)
                .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
            segment.target.start = time;
            segment.target.duration = Micros(duration);
            // A key stays on the moment of footage it was set on.
            cutlass_model::shift_keys(segment, -delta);
            if let Some(source) = segment.source_range.as_mut() {
                let source_delta = map_timeline_to_source(delta, speed)?;
                let source_duration = map_timeline_to_source(duration, speed)?;
                // Backward, the clip starts on its last source frame.
                let shift = if backward { 0 } else { source_delta };
                shift_source_start(source, shift, source_duration)?;
            }
        }
        TrimEdge::End => {
            let duration = time
                .0
                .checked_sub(segment.target.start.0)
                .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
            if duration <= 0 {
                return Err(EditError::Range(
                    cutlass_model::RangeError::NonPositiveDuration,
                ));
            }
            segment.target.duration = Micros(duration);
            if let Some(source) = segment.source_range.as_mut() {
                let source_duration = map_timeline_to_source(duration, speed)?;
                // Backward, the clip ends on its first source frame.
                let shift = if backward {
                    source
                        .duration
                        .0
                        .checked_sub(source_duration)
                        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?
                } else {
                    0
                };
                shift_source_start(source, shift, source_duration)?;
            }
        }
    }
    Ok(())
}

/// The trimmed edge stays on the media: the start at or after its first
/// frame, the end at or before its length when the material has one. A
/// clip that plays `backward` starts at its media's end.
fn within_media(
    draft: &Draft,
    segment: &Segment,
    edge: TrimEdge,
    backward: bool,
) -> Result<(), EditError> {
    let Some(source) = segment.source_range.as_ref() else {
        return Ok(());
    };
    let length = match draft.materials.get(segment.material_id.as_str()) {
        Some(MaterialRef::Video(video)) => video.duration.0,
        Some(MaterialRef::Audio(audio)) => audio.duration.0,
        _ => 0,
    };
    let past = if (edge == TrimEdge::Start) != backward {
        source.start.0 < 0
    } else {
        length > 0 && source.start.0.saturating_add(source.duration.0) > length
    };
    if past {
        return Err(EditError::SourceBounds);
    }
    Ok(())
}

fn shift_source_start(source: &mut TimeRange, delta: i64, duration: i64) -> Result<(), EditError> {
    if duration <= 0 {
        return Err(EditError::Range(
            cutlass_model::RangeError::NonPositiveDuration,
        ));
    }
    let start = source
        .start
        .0
        .checked_add(delta)
        .ok_or(EditError::Range(cutlass_model::RangeError::EndOverflow))?;
    source.start = Micros(start);
    source.duration = Micros(duration);
    Ok(())
}

#[cfg(test)]
mod tests {
    use cutlass_model::{Draft, MaterialVideo, Micros, Segment, TimeRange};

    use crate::edit::EditError;
    use crate::request::{Request, TrimEdge};
    use crate::session::Session;

    /// A clip showing 1 s to 3 s of a 4 s video, at 2 s on the timeline.
    fn open() -> Session {
        let mut draft = Draft::empty("D");
        draft.config.maintrack_adsorb = false;
        draft.tracks[0].id = "main".into();
        draft.materials.videos.push(MaterialVideo {
            id: "v".into(),
            duration: Micros(4_000_000),
            ..MaterialVideo::default()
        });
        let mut session = Session::open(draft);
        let mut clip = Segment::new("a", "v", TimeRange::new(2_000_000, 2_000_000));
        clip.source_range = Some(TimeRange::new(1_000_000, 2_000_000));
        session
            .apply(
                0,
                &[Request::Place {
                    track_id: "main".into(),
                    segment: Box::new(clip),
                }],
            )
            .unwrap();
        session
    }

    fn trim(edge: TrimEdge, time: i64) -> Request {
        Request::Trim {
            segment_id: "a".into(),
            edge,
            time: Micros(time),
        }
    }

    #[test]
    fn a_trim_reaches_the_media_ends_and_no_further() {
        let mut session = open();
        assert_eq!(
            session.apply(1, &[trim(TrimEdge::Start, 999_999)]),
            Err(EditError::SourceBounds)
        );
        assert_eq!(
            session.apply(1, &[trim(TrimEdge::End, 5_000_001)]),
            Err(EditError::SourceBounds)
        );
        session
            .apply(1, &[trim(TrimEdge::Start, 1_000_000)])
            .unwrap();
        session.apply(2, &[trim(TrimEdge::End, 5_000_000)]).unwrap();
        let source = session.draft().tracks[0].segments[0].source_range.clone();
        assert_eq!(source, Some(TimeRange::new(0, 4_000_000)));
    }

    /// [`open`] with the clip played backward: 3 s down to 1 s.
    fn backward() -> Session {
        let mut draft = open().draft().clone();
        draft.tracks[0].segments[0].reverse = true;
        Session::open(draft)
    }

    fn range(session: &Session) -> Option<TimeRange> {
        session.draft().tracks[0].segments[0].source_range.clone()
    }

    #[test]
    fn a_reversed_clip_is_trimmed_from_the_end_its_edge_shows() {
        // Its first half second shows 3 s down to 2.5 s.
        let mut session = backward();
        session
            .apply(0, &[trim(TrimEdge::Start, 2_500_000)])
            .unwrap();
        assert_eq!(range(&session), Some(TimeRange::new(1_000_000, 1_500_000)));
        // And its last half second 1.5 s down to 1 s.
        let mut session = backward();
        session.apply(0, &[trim(TrimEdge::End, 3_500_000)]).unwrap();
        assert_eq!(range(&session), Some(TimeRange::new(1_500_000, 1_500_000)));
    }

    #[test]
    fn a_reversed_trim_out_and_back_is_the_clip_it_was() {
        let mut session = backward();
        for (edge, out, back) in [
            (TrimEdge::Start, 2_700_000, 2_000_000),
            (TrimEdge::End, 3_100_000, 4_000_000),
        ] {
            let revision = session
                .apply(session.revision(), &[trim(edge, out)])
                .unwrap();
            session.apply(revision, &[trim(edge, back)]).unwrap();
            assert_eq!(range(&session), Some(TimeRange::new(1_000_000, 2_000_000)));
        }
    }

    #[test]
    fn a_reversed_trim_reaches_the_media_ends_and_no_further() {
        // One second of media is left past each edge.
        let mut session = backward();
        assert_eq!(
            session.apply(0, &[trim(TrimEdge::Start, 999_999)]),
            Err(EditError::SourceBounds)
        );
        assert_eq!(
            session.apply(0, &[trim(TrimEdge::End, 5_000_001)]),
            Err(EditError::SourceBounds)
        );
        assert_eq!(range(&session), Some(TimeRange::new(1_000_000, 2_000_000)));
        session
            .apply(0, &[trim(TrimEdge::Start, 1_000_000)])
            .unwrap();
        session.apply(1, &[trim(TrimEdge::End, 5_000_000)]).unwrap();
        assert_eq!(range(&session), Some(TimeRange::new(0, 4_000_000)));
    }

    #[test]
    fn a_clip_playing_its_reversed_file_trims_as_a_forward_one() {
        let mut draft = backward().draft().clone();
        draft.materials.videos[0].reverse_path = "backward.mp4".into();
        let mut session = Session::open(draft);
        session
            .apply(0, &[trim(TrimEdge::Start, 2_500_000)])
            .unwrap();
        assert_eq!(range(&session), Some(TimeRange::new(1_500_000, 1_500_000)));
    }

    /// The magnet on, with two clips packed on the main row: `a` shows 1 s
    /// to 3 s of a 4 s video from 0, and `b` 3 s to 4 s of it from 2 s.
    fn packed() -> Session {
        let mut draft = Draft::empty("D");
        draft.config.maintrack_adsorb = true;
        draft.tracks[0].id = "main".into();
        draft.materials.videos.push(MaterialVideo {
            id: "v".into(),
            duration: Micros(4_000_000),
            ..MaterialVideo::default()
        });
        let mut session = Session::open(draft);
        let mut a = Segment::new("a", "v", TimeRange::new(0, 2_000_000));
        a.source_range = Some(TimeRange::new(1_000_000, 2_000_000));
        let mut b = Segment::new("b", "v", TimeRange::new(2_000_000, 1_000_000));
        b.source_range = Some(TimeRange::new(3_000_000, 1_000_000));
        let place = |segment: Segment| Request::Place {
            track_id: "main".into(),
            segment: Box::new(segment),
        };
        session.apply(0, &[place(a), place(b)]).unwrap();
        session
    }

    fn spans(session: &Session) -> Vec<(String, TimeRange, Option<TimeRange>)> {
        session.draft().tracks[0]
            .segments
            .iter()
            .map(|segment| {
                (
                    segment.id.to_string(),
                    segment.target.clone(),
                    segment.source_range.clone(),
                )
            })
            .collect()
    }

    #[test]
    fn the_first_packed_clip_shows_earlier_footage_from_the_row_start() {
        let mut session = packed();
        session
            .apply(1, &[trim(TrimEdge::Start, -1_000_000)])
            .unwrap();
        assert_eq!(
            spans(&session),
            [
                (
                    "a".into(),
                    TimeRange::new(0, 3_000_000),
                    Some(TimeRange::new(0, 3_000_000))
                ),
                (
                    "b".into(),
                    TimeRange::new(3_000_000, 1_000_000),
                    Some(TimeRange::new(3_000_000, 1_000_000))
                ),
            ]
        );
    }

    #[test]
    fn a_packed_start_reaching_past_the_clip_before_keeps_the_order() {
        let mut session = packed();
        session
            .apply(
                1,
                &[Request::Trim {
                    segment_id: "b".into(),
                    edge: TrimEdge::Start,
                    // Before the start of `a`, which once took `b` ahead.
                    time: Micros(-500_000),
                }],
            )
            .unwrap();
        assert_eq!(
            spans(&session),
            [
                (
                    "a".into(),
                    TimeRange::new(0, 2_000_000),
                    Some(TimeRange::new(1_000_000, 2_000_000))
                ),
                (
                    "b".into(),
                    TimeRange::new(2_000_000, 3_500_000),
                    Some(TimeRange::new(500_000, 3_500_000))
                ),
            ]
        );
    }
}
