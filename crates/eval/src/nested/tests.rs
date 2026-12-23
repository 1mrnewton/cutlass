use cutlass_model::{Micros, TrackAttribute};

use super::*;

/// `inner` as the only clip, from 2 s to 3 s, of a draft named `id`.
pub(crate) fn grouped(inner: Draft, id: &str) -> Draft {
    let mut outer = Draft::empty(id);
    outer.fps = inner.fps;
    outer.canvas_config = inner.canvas_config.clone();
    let mut group = Segment::new("group", "inside", TimeRange::new(2_000_000, 1_000_000));
    group.source_range = Some(TimeRange::new(2_000_000, 1_000_000));
    outer.tracks[0].segments.push(group);
    outer.materials.drafts.push(cutlass_model::MaterialDraft {
        id: "inside".into(),
        draft: Some(Box::new(inner)),
        ..cutlass_model::MaterialDraft::default()
    });
    outer
}

/// The ids of `draft`'s clips in `range`, with whether each is drawn and
/// heard.
fn listed(draft: &Draft, range: Option<&TimeRange>) -> Vec<(String, bool, bool)> {
    nested_clips(draft, range)
        .iter()
        .map(|clip| (clip.segment.id.to_string(), clip.drawn, clip.heard))
        .collect()
}

/// A draft playing one clip `v` for a second from 2 s in.
fn plain() -> Draft {
    let mut draft = Draft::empty("D");
    draft.duration = Micros(3_000_000);
    draft.materials.videos.push(cutlass_model::MaterialVideo {
        id: "m".into(),
        kind: "video".into(),
        path: "walk.mp4".into(),
        duration: Micros(5_000_000),
        ..cutlass_model::MaterialVideo::default()
    });
    let mut segment = Segment::new("v", "m", TimeRange::new(2_000_000, 1_000_000));
    segment.source_range = Some(TimeRange::new(0, 1_000_000));
    draft.tracks[0].segments.push(segment);
    draft
}

#[test]
fn compounds_played_over_and_over_inside_each_other_are_not_listed_without_end() {
    use crate::nest::tests::thrice;

    assert_eq!(nested_clips(&thrice(5), None).len(), 243);
    // 3.4 billion clips, if all were listed.
    let deep = thrice(20);
    let clips = nested_clips(&deep, None);
    assert!(!clips.is_empty() && clips.len() <= MAX_WALKED_COMPOUNDS as usize);
    let shown = crate::recipe_effect_clips(&deep, &TimeRange::new(0, 1_000));
    assert!(shown.is_empty());
}

#[test]
fn a_clip_in_groups_is_listed_with_its_own_draft() {
    let draft = grouped(grouped(plain(), "one"), "two");
    let clips = nested_clips(&draft, None);
    assert_eq!(clips.len(), 1);
    assert_eq!(clips[0].draft.id.as_str(), "D");
    assert_eq!(listed(&draft, None), vec![("v".to_owned(), true, true)]);
    let before = TimeRange::new(0, 1);
    let mut late = draft.clone();
    late.tracks[0].segments[0].target.start = Micros(1_000_000);
    assert!(listed(&late, Some(&before)).is_empty());
}

#[test]
fn a_hidden_or_muted_group_hides_or_mutes_the_clips_in_it() {
    let draft = grouped(plain(), "one");
    let with = |flag: i32| {
        let mut draft = draft.clone();
        draft.tracks[0].attribute = TrackAttribute(flag);
        listed(&draft, None)
    };
    assert_eq!(
        with(TrackAttribute::HIDE),
        vec![("v".to_owned(), false, true)]
    );
    for muted in [TrackAttribute::MUTE, TrackAttribute::MUTE_BY_SOLO] {
        assert_eq!(with(muted), vec![("v".to_owned(), true, false)]);
    }
    let mut off = draft.clone();
    off.tracks[0].segments[0].visible = false;
    assert_eq!(listed(&off, None), vec![("v".to_owned(), false, false)]);
}

#[test]
fn a_group_that_holds_itself_is_not_gone_into_again() {
    let mut draft = grouped(plain(), "one");
    draft.id = "D".into();
    assert!(listed(&draft, None).is_empty());
}

/// A compound clip at 1 s to 3 s that plays its draft from 10 s, whose
/// clips `c0` to `c29` each last a second.
fn long(change: impl FnOnce(&mut Draft)) -> Draft {
    let mut inner = Draft::empty("inner");
    inner.duration = Micros(30_000_000);
    for second in 0..30 {
        let target = TimeRange::new(second * 1_000_000, 1_000_000);
        inner.tracks[0]
            .segments
            .push(Segment::new(format!("c{second}").as_str(), "m", target));
    }
    let mut outer = grouped(inner, "outer");
    let group = &mut outer.tracks[0].segments[0];
    group.target = TimeRange::new(1_000_000, 2_000_000);
    group.source_range = Some(TimeRange::new(10_000_000, 2_000_000));
    change(&mut outer);
    outer
}

fn soon(draft: &Draft, start: i64, length: i64) -> Vec<String> {
    drawn_soon(draft, &TimeRange::new(start, length))
        .map(|clip| clip.segment.id.to_string())
        .collect()
}

#[test]
fn only_what_a_compound_plays_in_the_range_is_drawn_soon() {
    let plain = long(|_| {});
    assert_eq!(soon(&plain, 0, 1_000_000), Vec::<String>::new());
    assert_eq!(soon(&plain, 0, 1_500_000), ["c10"]);
    assert_eq!(soon(&plain, 1_500_000, 1_000_000), ["c10", "c11"]);
    assert_eq!(soon(&plain, 2_500_000, 60_000_000), ["c11"]);
    assert_eq!(soon(&plain, 2_999_999, 1), ["c11"]);
    // The jobs that look ahead of what is shown still get all of it.
    assert_eq!(
        listed(&plain, Some(&TimeRange::new(0, 1_500_000))).len(),
        30
    );
    // In a compound clip of its own it is no different.
    let mut deep = grouped(plain.clone(), "outmost");
    deep.tracks[0].segments[0].source_range = Some(TimeRange::new(1_000_000, 1_000_000));
    assert_eq!(soon(&deep, 2_000_000, 500_000), ["c10"]);
    let hidden = long(|draft| draft.tracks[0].segments[0].visible = false);
    assert!(soon(&hidden, 0, 9_000_000).is_empty());
}

#[test]
fn a_compounds_speed_and_direction_say_what_it_draws_soon() {
    let fast = long(|draft| {
        let group = &mut draft.tracks[0].segments[0];
        group.speed = 4.0;
        group.source_range = Some(TimeRange::new(10_000_000, 8_000_000));
    });
    assert_eq!(soon(&fast, 1_000_000, 500_000), ["c10", "c11"]);
    let backward = long(|draft| {
        let group = &mut draft.tracks[0].segments[0];
        group.reverse = true;
        group.source_range = Some(TimeRange::new(10_000_000, 2_000_000));
    });
    let first = soon(&backward, 1_000_000, 500_000);
    // The first of what it plays, which backward is the last of its range.
    let map = cutlass_engine::placement_of(&backward, &backward.tracks[0].segments[0]).unwrap();
    let at = cutlass_engine::map_timeline(&map, Micros(1_000_000)).unwrap();
    assert_eq!(first, [format!("c{}", at.0 / 1_000_000)]);
    assert_eq!(first, ["c11"]);
}
