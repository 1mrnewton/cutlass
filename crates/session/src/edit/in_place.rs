//! Requests that change one clip where it is.
//!
//! After every request the edit holds each clip's place against where it
//! was, so followers, groups and the packed main lane keep up. That is a
//! walk of every clip in the project. A change of a caption's look sent to
//! every caption is one request a caption, so the walk ran once a caption:
//! the cost grew with the square of the count, on every step of a slider.
//! A request named here moves no clip, makes none and takes none away, so
//! there is nothing for that walk to find and it is not made.

use crate::request::Request;

/// Whether `request` leaves every clip's start, length, lane and links as
/// they are. Caption styling, placement, gain and graph edits only
/// change properties or materials. Treat every other edit as a move.
pub(super) fn keeps_every_clip_in_place(request: &Request) -> bool {
    matches!(
        request,
        Request::SetVolume { .. }
            | Request::SetKeyframeGraph { .. }
            | Request::SetCustomKeyframeGraph { .. }
            | Request::SetTextSize { .. }
            | Request::SetTextColor { .. }
            | Request::SetTextAlign { .. }
            | Request::SetTextPattern { .. }
            | Request::SetTextSlant { .. }
            | Request::SetLetterSpacing { .. }
            | Request::SetLineSpacing { .. }
            | Request::SetLineWidth { .. }
            | Request::SetTextFont { .. }
            | Request::SetTextOutline { .. }
            | Request::SetTextShadow { .. }
            | Request::SetTextShadowOpacity { .. }
            | Request::SetTextCurve { .. }
            | Request::SetTextBackground { .. }
            | Request::SetTextBackgroundBox { .. }
            | Request::SetTextBubble { .. }
            | Request::SetCaptionStyle { .. }
            | Request::SetCaptionStagger { .. }
            | Request::SetCaptionAccent { .. }
            | Request::SetPosition { .. }
            | Request::SetScale { .. }
            | Request::SetUniformScale { .. }
            | Request::SetScaleAxes { .. }
    )
}

#[cfg(test)]
thread_local! {
    static WALKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Count one walk of every clip, so a test can hold the number.
#[cfg(test)]
pub(super) fn count_walk() {
    WALKS.with(|walks| walks.set(walks.get() + 1));
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use cutlass_model::{
        Draft, LinkageSettings, MaterialId, MaterialText, Micros, Segment, SegmentId, TimeRange,
        Track, TrackFlag, TrackId, TrackType,
    };

    use super::{WALKS, keeps_every_clip_in_place};
    use crate::edit::{
        EditError, apply_all, apply_request, carry, check_lengths, drop_emptied_lanes, early,
        early_clips, linkage, magnet, name_record, note_held_lanes, sync_duration, transition,
    };
    use crate::request::Request;

    /// The edit as it ran before any request was let past the walk: every
    /// request is held against the clips as they were, and the main lane
    /// packed after each.
    fn apply_walking_every_time(
        draft: &mut Draft,
        requests: &[Request],
        settings: &LinkageSettings,
    ) -> Result<(), EditError> {
        let mut held = BTreeSet::new();
        note_held_lanes(draft, &mut held);
        let blended = transition::on_cuts(draft);
        let early = early_clips(draft);
        let rows = draft.tracks.iter().map(|track| track.id.clone()).collect();
        let mut carried = BTreeSet::new();
        for request in requests {
            let before = carry::Before::of(draft);
            let named = name_record(draft, request);
            apply_request(draft, named.as_ref().unwrap_or(request))?;
            let waiting = linkage::after_request(draft, &before, settings)?;
            magnet::pack(draft, &before, &waiting, settings)?;
            early::note_carried(draft, settings, &mut carried);
            note_held_lanes(draft, &mut held);
        }
        let new = early_clips(draft).difference(&early).cloned().collect();
        early::start_at_zero(draft, &new, &carried, settings)?;
        note_held_lanes(draft, &mut held);
        carry::tidy(draft, &rows);
        transition::drop_parted(draft, &blended);
        drop_emptied_lanes(draft, &held);
        check_lengths(draft)?;
        sync_duration(draft);
        Ok(())
    }

    fn caption(draft: &mut Draft, lane: usize, id: &str, start: i64) {
        draft.materials.texts.push(MaterialText {
            id: MaterialId::new(format!("text-{id}")),
            content: "word".to_owned(),
            ..MaterialText::default()
        });
        draft.tracks[lane].segments.push(Segment::new(
            id,
            format!("text-{id}"),
            TimeRange::new(start, 400_000),
        ));
    }

    /// A project that is not at rest: the main lane has a gap the magnet
    /// will close, a title is grouped with the first main clip and a note
    /// follows the second, so the first pack moves all four. `captions`
    /// captions are on the subtitle lane.
    fn project(captions: usize) -> Draft {
        let mut draft = crate::edit::test_draft("D");
        draft.tracks[0].id = TrackId::new("main");
        draft.config.maintrack_adsorb = true;
        let mut first = Segment::new("v0", "media", TimeRange::new(500_000, 1_000_000));
        first.group_id = "group".to_owned();
        draft.tracks[0].segments.push(first);
        draft.tracks[0].segments.push(Segment::new(
            "v1",
            "media",
            TimeRange::new(3_000_000, 1_000_000),
        ));
        let mut subtitles = Track::main("subs");
        subtitles.kind = TrackType::Text;
        subtitles.flag = TrackFlag::TextSubtitle;
        draft.tracks.push(subtitles);
        for index in 0..captions {
            let start = i64::try_from(index).unwrap() * 500_000;
            caption(&mut draft, 1, &format!("c{index}"), start);
        }
        let mut titles = Track::main("titles");
        titles.kind = TrackType::Text;
        draft.tracks.push(titles);
        caption(&mut draft, 2, "grouped", 600_000);
        draft.tracks[2].segments[0].group_id = "group".to_owned();
        let mut notes = Track::main("notes");
        notes.kind = TrackType::Text;
        draft.tracks.push(notes);
        caption(&mut draft, 3, "follower", 3_200_000);
        linkage::link(&mut draft, &"v1".into(), &"follower".into()).unwrap();
        draft
    }

    fn captions_of(draft: &Draft) -> Vec<SegmentId> {
        draft.tracks[1]
            .segments
            .iter()
            .map(|segment| segment.id.clone())
            .collect()
    }

    /// One of each request that is let past the walk, for clip `id`.
    fn every_kind(id: &SegmentId) -> Vec<Request> {
        let segment_id = id.clone();
        let face = || "face.ttf".to_owned();
        vec![
            Request::SetTextSize {
                segment_id: segment_id.clone(),
                size: 31.0,
                face: face(),
            },
            Request::SetTextColor {
                segment_id: segment_id.clone(),
                color: "#12AB34".to_owned(),
                face: face(),
            },
            Request::SetTextAlign {
                segment_id: segment_id.clone(),
                alignment: 2,
                face: face(),
                line_width: 0.5,
            },
            Request::SetTextPattern {
                segment_id: segment_id.clone(),
                bold: true,
                italic: true,
                underline: false,
                face: face(),
            },
            Request::SetTextSlant {
                segment_id: segment_id.clone(),
                degrees: 6.0,
            },
            Request::SetLetterSpacing {
                segment_id: segment_id.clone(),
                spacing: 0.1,
                face: face(),
            },
            Request::SetLineSpacing {
                segment_id: segment_id.clone(),
                spacing: 0.2,
                face: face(),
            },
            Request::SetLineWidth {
                segment_id: segment_id.clone(),
                width: 0.6,
                face: face(),
            },
            Request::SetTextFont {
                segment_id: segment_id.clone(),
                face: "other.ttf".to_owned(),
            },
            Request::SetTextOutline {
                segment_id: segment_id.clone(),
                color: "#000000".to_owned(),
                width: 0.05,
            },
            Request::SetTextShadow {
                segment_id: segment_id.clone(),
                color: "#000000".to_owned(),
                distance: 8.0,
                angle: -45.0,
                blur: 0.4,
            },
            Request::SetTextShadowOpacity {
                segment_id: segment_id.clone(),
                opacity: 0.5,
            },
            Request::SetTextCurve {
                segment_id: segment_id.clone(),
                on: true,
                degrees: 90.0,
            },
            Request::SetTextBackground {
                segment_id: segment_id.clone(),
                color: "#202020".to_owned(),
                alpha: 0.8,
                round: 0.2,
            },
            Request::SetTextBackgroundBox {
                segment_id: segment_id.clone(),
                lines: false,
                width: 0.1,
                height: 0.1,
                offset_x: 0.0,
                offset_y: 0.0,
            },
            Request::SetTextBubble {
                segment_id: segment_id.clone(),
                bubble: String::new(),
            },
            Request::SetCaptionStyle {
                segment_id: segment_id.clone(),
                style: cutlass_model::CAPTION_STYLE_KEYS[0].to_owned(),
            },
            Request::SetCaptionStagger {
                segment_id: segment_id.clone(),
                millis: 40,
            },
            Request::SetCaptionAccent {
                segment_id: segment_id.clone(),
                color: "#FFEE00".to_owned(),
            },
            Request::SetPosition {
                segment_id: segment_id.clone(),
                x: 0.1,
                y: -0.6,
            },
            Request::SetScale {
                segment_id: segment_id.clone(),
                scale: 1.3,
            },
            Request::SetUniformScale {
                segment_id: segment_id.clone(),
                on: false,
            },
            Request::SetScaleAxes {
                segment_id,
                x: 1.2,
                y: 0.9,
            },
        ]
    }

    fn walks(run: impl FnOnce()) -> usize {
        WALKS.with(|walks| walks.set(0));
        run();
        WALKS.with(std::cell::Cell::get)
    }

    /// Both ways of running `requests` on `draft`: the result and the
    /// draft each leaves. They must be the same.
    fn both_ways(draft: &Draft, requests: &[Request], settings: &LinkageSettings) {
        let mut quick = draft.clone();
        let mut walked = draft.clone();
        let quick_result = apply_all(&mut quick, requests, settings);
        let walked_result = apply_walking_every_time(&mut walked, requests, settings);
        assert_eq!(quick_result, walked_result);
        assert_eq!(quick, walked);
    }

    #[test]
    fn gain_and_graph_edits_keep_the_same_followers_as_a_full_walk() {
        let mut draft = project(3);
        draft.tracks[0].segments[0]
            .common_keyframes
            .push(cutlass_model::CommonKeyframeGroup {
                property_type: "KFTypePositionX".to_owned(),
                keyframe_list: [0, 500_000]
                    .map(|time| cutlass_model::CommonKeyframe {
                        time_offset: Micros(time),
                        values: vec![0.5],
                        ..Default::default()
                    })
                    .to_vec(),
                ..Default::default()
            });
        let settings = LinkageSettings::default();
        let gain = Request::SetVolume {
            segment_id: "v0".into(),
            volume: 0.5,
        };
        let clear = Request::SetKeyframeGraph {
            segment_id: "v0".into(),
            offset: Micros(500_000),
            graph: None,
            properties: vec![],
        };
        let custom = Request::SetCustomKeyframeGraph {
            segment_id: "v0".into(),
            offset: Micros(500_000),
            properties: vec![],
            points: (0..=3)
                .map(|i| {
                    let mut point = cutlass_model::GraphPoint::default();
                    point.point.x = f64::from(i) / 3.0;
                    point.kind = i64::from(i == 1 || i == 2);
                    point.point.y = point.point.x;
                    point
                })
                .collect(),
        };
        for request in [&gain, &clear, &custom] {
            assert!(keeps_every_clip_in_place(request));
            both_ways(&draft, std::slice::from_ref(request), &settings);
        }
        // The first edit closes the gap. The next one starts packed.
        apply_all(&mut draft, &[custom], &settings).unwrap();
        assert_eq!(draft.keyframe_graph_list.len(), 1);
        both_ways(&draft, &[gain, clear], &settings);
    }

    #[test]
    fn every_look_request_is_let_past_and_each_one_applies() {
        let draft = project(3);
        let kinds = every_kind(&"c1".into());
        assert_eq!(kinds.len(), 23);
        for request in &kinds {
            assert!(keeps_every_clip_in_place(request), "{request:?}");
            let mut edited = draft.clone();
            apply_all(
                &mut edited,
                std::slice::from_ref(request),
                &LinkageSettings::default(),
            )
            .unwrap_or_else(|error| panic!("{request:?}: {error:?}"));
        }
    }

    /// Each look request, alone and for every caption, leaves the draft a
    /// walk after every request leaves, on a project the first pack still
    /// has work in: the gap closes, the group and the follower go along.
    #[test]
    fn a_look_change_leaves_what_the_walk_after_every_request_left() {
        let draft = project(12);
        let captions = captions_of(&draft);
        for linked in [true, false] {
            let settings = LinkageSettings {
                enabled: linked,
                ..LinkageSettings::default()
            };
            for kind in 0..23 {
                let alone = vec![every_kind(&captions[4])[kind].clone()];
                both_ways(&draft, &alone, &settings);
                let all: Vec<Request> = captions
                    .iter()
                    .map(|id| every_kind(id)[kind].clone())
                    .collect();
                both_ways(&draft, &all, &settings);
            }
            // A look change on a main clip and on the linked clips too.
            for id in ["v0", "v1", "grouped", "follower"] {
                let placed = vec![
                    Request::SetPosition {
                        segment_id: id.into(),
                        x: 0.2,
                        y: 0.2,
                    },
                    Request::SetScale {
                        segment_id: id.into(),
                        scale: 0.7,
                    },
                ];
                both_ways(&draft, &placed, &settings);
            }
        }
        let mut packed = draft.clone();
        apply_all(
            &mut packed,
            &[every_kind(&captions[0])[0].clone()],
            &LinkageSettings::default(),
        )
        .unwrap();
        let main = &packed.tracks[0].segments;
        assert_eq!(main[0].target.start, Micros(0), "the gap still closes");
        assert_eq!(main[1].target.start, Micros(1_000_000));
        assert_eq!(
            packed.tracks[2].segments[0].target.start,
            Micros(100_000),
            "the grouped title goes back with its clip"
        );
        assert_eq!(
            packed.tracks[3].segments[0].target.start,
            Micros(1_200_000),
            "the follower goes back with its owner"
        );
    }

    /// Look changes before, between and after requests that move, cut and
    /// remove clips leave the same draft, as each of those still gets its walk.
    #[test]
    fn look_changes_mixed_with_moves_leave_the_same_draft() {
        let draft = project(8);
        let captions = captions_of(&draft);
        let size = |id: &SegmentId, size: f64| Request::SetTextSize {
            segment_id: id.clone(),
            size,
            face: "face.ttf".to_owned(),
        };
        let requests = vec![
            size(&captions[0], 20.0),
            Request::Move {
                segment_id: "v1".into(),
                track_id: TrackId::new("main"),
                start: Micros(0),
            },
            size(&captions[1], 21.0),
            size(&"follower".into(), 22.0),
            Request::Remove {
                segment_id: captions[2].clone(),
            },
            size(&captions[3], 23.0),
            Request::Remove {
                segment_id: "v0".into(),
            },
            size(&captions[4], 24.0),
        ];
        let mut edited = draft.clone();
        apply_all(&mut edited, &requests, &LinkageSettings::default()).unwrap();
        assert!(
            !edited.tracks[0]
                .segments
                .iter()
                .any(|clip| clip.id.as_str() == "v0")
        );
        for linked in [true, false] {
            let settings = LinkageSettings {
                enabled: linked,
                ..LinkageSettings::default()
            };
            both_ways(&draft, &requests, &settings);
            for end in 0..requests.len() {
                both_ways(&draft, &requests[..end], &settings);
            }
        }
    }

    /// A look change that is refused stops the edit with the same refusal,
    /// first, last or in the middle.
    #[test]
    fn a_refused_look_change_is_refused_the_same() {
        let draft = project(4);
        let captions = captions_of(&draft);
        let good = every_kind(&captions[0])[0].clone();
        let missing = every_kind(&"nobody".into())[0].clone();
        let bad_colour = Request::SetTextColor {
            segment_id: captions[1].clone(),
            color: "red".to_owned(),
            face: String::new(),
        };
        let settings = LinkageSettings::default();
        for refused in [missing, bad_colour] {
            for requests in [
                vec![refused.clone()],
                vec![good.clone(), refused.clone()],
                vec![good.clone(), refused.clone(), good.clone()],
            ] {
                let mut edited = draft.clone();
                assert!(apply_all(&mut edited, &requests, &settings).is_err());
                both_ways(&draft, &requests, &settings);
            }
        }
    }

    /// The bound: a look change for every caption walks the project's clips
    /// no times, however many captions there are, where it walked once a
    /// caption. A request that moves a clip still gets one walk.
    #[test]
    fn a_look_change_for_every_caption_does_not_walk_the_project_each_time() {
        for count in [10, 400] {
            let draft = project(count);
            let captions = captions_of(&draft);
            let all: Vec<Request> = captions
                .iter()
                .map(|id| every_kind(id)[0].clone())
                .collect();
            assert_eq!(all.len(), count);
            let mut edited = draft.clone();
            let walked = walks(|| {
                apply_all(&mut edited, &all, &LinkageSettings::default()).unwrap();
            });
            assert_eq!(walked, 0, "{count} captions");
            let mut reference = draft.clone();
            apply_walking_every_time(&mut reference, &all, &LinkageSettings::default()).unwrap();
            assert_eq!(edited, reference);
        }
        let draft = project(10);
        let mut edited = draft.clone();
        let walked = walks(|| {
            apply_all(
                &mut edited,
                &[
                    every_kind(&"c0".into())[0].clone(),
                    Request::Move {
                        segment_id: "c1".into(),
                        track_id: TrackId::new("subs"),
                        start: Micros(9_000_000),
                    },
                    every_kind(&"c2".into())[0].clone(),
                ],
                &LinkageSettings::default(),
            )
            .unwrap();
        });
        assert_eq!(walked, 1);
    }

    #[test]
    fn a_request_that_moves_makes_or_removes_a_clip_is_not_let_past() {
        let moved = [
            Request::Move {
                segment_id: "a".into(),
                track_id: TrackId::new("main"),
                start: Micros(0),
            },
            Request::Remove {
                segment_id: "a".into(),
            },
            Request::Split {
                segment_id: "a".into(),
                at: Micros(10),
                right_id: "b".into(),
            },
            Request::SetMagnet { on: true },
            Request::SetOpacity {
                segment_id: "a".into(),
                opacity: 0.5,
            },
        ];
        for request in &moved {
            assert!(!keeps_every_clip_in_place(request), "{request:?}");
        }
    }
}
