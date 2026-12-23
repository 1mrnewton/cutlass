use cutlass_model::Micros;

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
