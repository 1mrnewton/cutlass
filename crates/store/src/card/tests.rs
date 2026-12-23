use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cutlass_model::{
    Draft, MaterialDraft, MaterialVideo, Micros, Segment, SlotFit, SlotTakes, TemplateMark,
    TimeRange, template_length, template_slots,
};

use super::light;
use crate::folder::DRAFT_FILE;
use crate::{Folder, TemplateSummary, listed_project};

struct Temp(PathBuf);

impl Temp {
    fn new() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("cutlass-card-{}-{n}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn film() -> Draft {
    let mut draft = Draft::empty("film");
    draft.name = "Film".to_owned();
    draft.duration = Micros(7_000_000);
    draft.canvas_config.width = 1080;
    draft.canvas_config.height = 1920;
    draft
}

/// A film of `clips` clips that play one inside draft, a template or not.
fn nested(template: bool, clips: i64) -> Draft {
    let mut draft = film();
    let mut inside = MaterialDraft::compound("nest".into(), "Beach", Draft::empty("inside"));
    inside.template = template;
    draft.materials.drafts.push(inside);
    for at in 0..clips {
        let target = TimeRange::new(at * 1_000_000, 1_000_000);
        let clip = Segment::new(format!("clip-{at}").as_str(), "nest", target);
        draft.tracks[0].segments.push(clip);
    }
    draft
}

/// Everything a card of `draft` says.
fn said(draft: &Draft) -> impl PartialEq + std::fmt::Debug {
    (
        (draft.name.clone(), draft.duration),
        (draft.canvas_config.width, draft.canvas_config.height),
        template_length(draft),
        template_slots(draft),
        TemplateSummary::of(draft),
    )
}

/// A template with slots over a video, a photo, a sticker and a compound
/// clip, a text and music.
fn slotted() -> Draft {
    let mut draft = nested(false, 1);
    let slot = TemplateMark::slot(SlotTakes::Either);
    draft.tracks[0].segments[0].template_mark = Some(slot);
    for (at, kind) in ["video", "photo", "sticker"].into_iter().enumerate() {
        let mut video = MaterialVideo::new(kind);
        video.kind = kind.to_owned();
        draft.materials.videos.push(video);
        let start = 1_000_000 * (3 - i64::try_from(at).unwrap());
        let mut clip = Segment::new(kind, kind, TimeRange::new(start, 1_000_000));
        clip.source_range = Some(TimeRange::new(0, 2_000_000));
        clip.template_mark = Some(TemplateMark::Slot {
            takes: SlotTakes::Either,
            filled: at == 1,
            group: 0,
            fit: SlotFit::Fit,
            muted: at == 2,
            cover: Some(Micros(5)),
            shape: Some([4, 3]),
        });
        draft.tracks[0].segments.push(clip);
    }
    for (id, mark) in [("words", TemplateMark::Text), ("song", TemplateMark::Music)] {
        let mut clip = Segment::new(id, id, TimeRange::new(0, 9_000_000));
        clip.template_mark = Some(mark);
        draft.tracks[0].segments.push(clip);
    }
    draft
}

#[test]
fn a_card_says_what_the_whole_folder_does() {
    let mut plain = film();
    plain.materials.videos.push(MaterialVideo::new("video"));
    let target = TimeRange::new(0, 1_000_000);
    plain.tracks[0]
        .segments
        .push(Segment::new("clip", "video", target));
    let cases = [
        (film(), false),
        (plain, false),
        (nested(true, 1), true),
        (nested(true, 2), false),
        (nested(false, 1), false),
        (slotted(), false),
    ];
    for (at, (draft, as_template)) in cases.into_iter().enumerate() {
        for on_timeline in [false, true] {
            let temp = Temp::new();
            let mut folder = Folder::new(draft.clone());
            if on_timeline {
                folder.set_on_timeline();
            }
            folder.save(&temp.0).unwrap();
            let whole = Folder::read(&temp.0).unwrap();
            let (card, opens) = light(&temp.0).unwrap();
            assert_eq!(opens, whole.opens_as_template(), "{at}");
            assert_eq!(opens, as_template && !on_timeline, "{at}");
            assert_eq!(said(&card), said(&whole.draft), "{at}");
        }
    }
}

#[test]
fn a_card_reads_the_top_draft_alone() {
    let temp = Temp::new();
    let folder = Folder::new(film());
    folder.save(&temp.0).unwrap();
    // Were a timeline's own copy read too, this one would be refused.
    let other = temp.0.join("Timelines").join("other");
    fs::create_dir_all(&other).unwrap();
    fs::write(other.join(DRAFT_FILE), "[".repeat(1_000)).unwrap();
    assert!(Folder::read(&temp.0).is_err());
    assert_eq!(listed_project(&temp.0).unwrap().name, "Film");
}

#[test]
fn a_file_that_is_no_draft_has_no_card() {
    for text in ["{}", "[]", r#"{"id":"a"}"#, r#"{"id":"a","version":"x"}"#] {
        let temp = Temp::new();
        fs::write(temp.0.join(DRAFT_FILE), text).unwrap();
        assert!(listed_project(&temp.0).is_none(), "{text}");
    }
}
